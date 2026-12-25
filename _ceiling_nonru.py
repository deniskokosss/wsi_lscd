#!/usr/bin/env python3
"""OOS AnnotRI@2.5 ceiling for the non-Russian benchmarks (split-half at high
density).

Fit CC on a
random `frac` of a word's gold judgment edges, score AnnotRI@2.5 on the
held-out edges restricted to fit-covered nodes, 12 seeds per density
{0.90, 0.95, 0.99}. Ceiling per bench = seed-mean oos_covered at the highest
density whose average covered-eval count is >= MIN_EVAL_COV.

The split RNG uses crc32(word) for reproducibility.

Env overrides for smoke tests: CEIL_BENCHES (comma list), CEIL_MAX_WORDS,
CEIL_FRACS ("0.95:2,0.99:2"), CEIL_OUT (output prefix).

Writes {prefix}_runs.tsv (raw) and {prefix}_by_bench.tsv (summary).
"""
import os
import sys
import zlib
from multiprocessing import Pool as OuterPool  # bind BEFORE patching mp.Pool

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, 'src')
from summer_wsi_eval import read_data, hri  # noqa: E402
import correlation_clustering as ccmod  # noqa: E402
from correlation_clustering import cluster_correlation_search  # noqa: E402


class _SerialPool:
    def __init__(self, *a, **k):
        pass

    def starmap(self, fn, iterable):
        return [fn(*args) for args in iterable]

    def close(self):
        pass


ccmod.mp.Pool = _SerialPool

BENCHES = ['dwug_en12', 'dwug_de12', 'dwug_sv12', 'dwug_zh12', 'dwug_es12',
           'dwug_no12', 'dwug_no23']
if os.environ.get('CEIL_BENCHES'):
    BENCHES = os.environ['CEIL_BENCHES'].split(',')
FRACS_SEEDS = {0.90: 12, 0.95: 12, 0.99: 12}
if os.environ.get('CEIL_FRACS'):
    FRACS_SEEDS = {float(p.split(':')[0]): int(p.split(':')[1])
                   for p in os.environ['CEIL_FRACS'].split(',')}
MAX_WORDS = int(os.environ.get('CEIL_MAX_WORDS', 0))
OUT = os.environ.get('CEIL_OUT', 'ceiling_nonru')
THRESH = 2.5
MIN_EVAL_COV = 8  # per-seed avg covered eval pairs needed to trust a density

WORDS = {}  # (bench, word) -> (nodes, judgments)
for bench in BENCHES:
    targets = sorted(os.listdir(f'{bench}/data/'))
    gold_wic_dfs, gold_wsi_dfs, _, _ = read_data(bench)
    n_before = len(WORDS)
    for wi, t in enumerate(targets):
        if MAX_WORDS and len(WORDS) - n_before >= MAX_WORDS:
            break
        gwic = gold_wic_dfs[wi]
        gw = gold_wsi_dfs[wi] if wi < len(gold_wsi_dfs) else None
        if gw is not None and 'cluster' in gw and (gw['cluster'] != -1).any():
            nodes = gw[gw['cluster'] != -1]['identifier'].tolist()
        else:  # no inferred senses — nodes straight from the judgments
            nodes = sorted(set(gwic['identifier1']) | set(gwic['identifier2']))
        nodeset = set(nodes)
        jd = gwic[gwic['identifier1'].isin(nodeset)
                  & gwic['identifier2'].isin(nodeset)].reset_index(drop=True)
        if len(jd) >= 20:
            WORDS[(bench, t)] = (nodes, jd)
    print(f'{bench}: {sum(1 for k in WORDS if k[0] == bench)} words usable',
          flush=True)


def cc_partition(nodes, edges_df, seed):
    idx = {u: i for i, u in enumerate(nodes)}
    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    for r in edges_df.itertuples(index=False):
        i, j = idx.get(r.identifier1), idx.get(r.identifier2)
        if i is not None and j is not None:
            G.add_edge(i, j, weight=r.judgment - THRESH)
    np.random.seed(seed)
    classes, _ = cluster_correlation_search(G)
    labels = np.zeros(len(nodes), dtype=int)
    for k, cl in enumerate(classes):
        for i in cl:
            labels[i] = k
    return pd.DataFrame({'identifier': list(nodes), 'cluster': labels})


def run_task(args):
    bench, word, frac, seed = args
    nodes, jd = WORDS[(bench, word)]
    rng = np.random.default_rng(
        [seed, zlib.crc32(word.encode('utf-8')) % 2**31, int(frac * 100)])
    m = rng.random(len(jd)) < frac
    fit, ev = jd[m], jd[~m]
    if len(fit) < 5 or len(ev) < 3:
        return None
    part = cc_partition(nodes, fit, seed=seed)
    covered = set(fit['identifier1']) | set(fit['identifier2'])
    ev_cov = ev[ev['identifier1'].isin(covered)
                & ev['identifier2'].isin(covered)]
    if len(ev_cov) < 3:
        return None
    return dict(bench=bench, word=word, frac=frac, seed=seed,
                n_eval_cov=len(ev_cov),
                oos_covered=hri(part, ev_cov, thresh=THRESH)[0])


if __name__ == '__main__':
    tasks = [(bench, word, frac, seed)
             for (bench, word) in WORDS
             for frac, nseeds in FRACS_SEEDS.items()
             for seed in range(nseeds)]
    print(f'{len(tasks)} CC fits over {len(WORDS)} words', flush=True)
    nproc = min(12, max(2, (os.cpu_count() or 8) - 2))
    rows, done = [], 0
    with OuterPool(processes=nproc) as pool:
        for res in pool.imap_unordered(run_task, tasks, chunksize=8):
            done += 1
            if res is not None:
                rows.append(res)
            if done % 500 == 0:
                print(f'{done}/{len(tasks)} fits done', flush=True)
                pd.DataFrame(rows).to_csv(f'{OUT}_runs.partial.tsv',
                                          sep='\t', index=False)

    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}_runs.tsv', sep='\t', index=False)

    print('\n=== ceiling by bench ===')
    out = []
    for bench in BENCHES:
        sub = df[df.bench == bench]
        pick = None
        for frac in sorted(FRACS_SEEDS, reverse=True):
            fs = sub[sub.frac == frac]
            if len(fs) and fs.groupby('seed')['n_eval_cov'].sum().mean() \
                    >= MIN_EVAL_COV * fs['word'].nunique() * 0.5:
                pick = frac
                break
        if pick is None:
            pick = min(FRACS_SEEDS)
        fs = sub[sub.frac == pick]
        # seed-level mean of per-word oos (words equally weighted, as in hri
        # benchmark averaging)
        sm = fs.groupby(['seed', 'word'])['oos_covered'].mean() \
               .groupby('seed').mean()
        m, sd = sm.mean(), sm.std(ddof=1)
        out.append(dict(bench=bench, frac=pick, ceiling=round(m, 3),
                        sd=round(sd, 3), seeds=len(sm),
                        words=fs['word'].nunique()))
        print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(f'{OUT}_by_bench.tsv', sep='\t', index=False)
    print(f'wrote {OUT}_runs.tsv, {OUT}_by_bench.tsv')
