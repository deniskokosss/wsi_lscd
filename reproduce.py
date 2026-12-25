"""Run the benchmark systems or summarize their saved evaluation rows (Python 3.10+)."""
import argparse
import csv
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile

BENCHES = ("en12", "de12", "sv12", "zh12", "es12", "no12", "no23", "ru12", "ru13", "ru23")
SYSTEMS = ("baseline", "edges", "threshold", "quest")
TASKS = ("wsi-human_rand_score@2.5", "wsi-adjusted_rand_score", "lsc_gc_jsd")
CONFIG = Path("src/conf")
REFERENCE = Path("results")


def command(system, bench, output, args):
    cmd = [sys.executable, "src/summer_wsi_eval.py", "-b", "dwug_" + bench,
           "--wsi_lsc", "-o", str(output)]
    vectorizer = args.vectorizer or str(CONFIG / "vectorizer/cpu/glm.yaml")
    if args.words:
        cmd += ["--words", args.words]
    if system == "deepmistake":
        cmd += ["-vc", str(CONFIG / "vectorizer/dm_enrues.yaml"),
                "-cc", str(CONFIG / "clusterer/correlation_clustering_dm2.yaml"),
                "--metric", "precomputed"]
    elif system in ("baseline", "glossreader"):
        cmd += ["-vc", vectorizer, "-cc", str(CONFIG / "clusterer/correlation_clustering_glm2.yaml"),
                "--metric", "vectorizer.glm_vectorizer.norm_l1"]
        if args.seed:
            cmd += ["--layer_suffix", f"s{args.seed}"]
    else:
        cut = 5.5 if bench in ("en12", "zh12", "no12", "no23") else 7.5
        name = {"quest": f"g20_bayes_rv_cc{int(cut * 10)}",
                "edges": "edges", "threshold": "thetaonly"}[system]
        cmd += ["--adapter", "WIC_LLM", "--wic_llm_cfg",
                str(CONFIG / f"wic_llm/q35_b100_{name}.yaml"),
                "--wic_llm_set", f"vectorizer_cfg_path={vectorizer}",
                "--wic_llm_set", f"cc_threshold={cut}"]
        if args.seed:
            cmd += ["--wic_llm_set", f"cc_seed={args.seed}"]
        if args.cache_tag:
            cmd += ["--wic_llm_set", f"cache_tag={args.cache_tag}"]
    return cmd


def scores(path):
    data = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            bench = row["benchmark"].removeprefix("dwug_")
            task = row["task"]
            if task not in TASKS or (bench.startswith("ru") and task == TASKS[1]):
                continue
            value = float(row["score"])
            if task == TASKS[2] and bench.startswith("ru"):
                value = abs(value)
            key = bench, task
            if key in data or not math.isfinite(value):
                raise ValueError(f"{path}: duplicate or non-finite score for {key}")
            data[key] = value
    return data


def format_scores(values):
    return " / ".join("—" if v is None else f"{v:.3f}" for v in values)


def report(args):
    systems = (args.system,) if args.system else SYSTEMS
    benches = args.bench or BENCHES
    if len(set(benches)) != len(benches):
        raise ValueError("A benchmark was requested twice")
    table = {}
    for system in systems:
        if args.runs:
            data = {}
            for bench in benches:
                data.update(scores(Path("runs/full") / system / f"{bench}.tsv"))
        else:
            data = scores(REFERENCE / f"{system}.tsv")
        for bench in benches:
            table[system, bench] = [
                None if bench.startswith("ru") and task == TASKS[1] else data[bench, task]
                for task in TASKS
            ]
        table[system, "mean"] = [
            statistics.mean(x for x in col if x is not None) if any(x is not None for x in col) else None
            for col in zip(*(table[system, b] for b in benches))
        ]
    print("AnnotRI@2.5 / ARI / Spearman rho (absolute for Russian)")
    print("| benchmark | " + " | ".join(systems) + " |")
    print("|---" * (len(systems) + 1) + "|")
    for bench in (*benches, "mean"):
        print(f"| {bench} | " + " | ".join(format_scores(table[s, bench]) for s in systems) + " |")


def seeds(args):
    for system in ("baseline", "quest"):
        runs = [scores(REFERENCE / f"{system}{suffix}.tsv")
                for suffix in ("", "_s1", "_s2", "_s3", "_s4")]
        for bench in ("en12", "ru23"):
            metrics = []
            for task in TASKS:
                if bench == "ru23" and task == TASKS[1]:
                    metrics.append("—")
                    continue
                values = [data[bench, task] for data in runs]
                metrics.append(f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}")
            print(system, bench, " / ".join(metrics))


def run(args):
    systems = ("baseline", "quest", "threshold", "edges") if args.system == "all" else (args.system,)
    for system in systems:
        name = system + (f"_s{args.seed}" if args.seed else "")
        folder = Path("runs") / ("smoke" if args.words else "full") / name
        for bench in args.bench or BENCHES:
            target = folder / f"{bench}.tsv"
            if args.dry_run:
                print(f"CC_SEED_OFFSET={args.seed}", shlex.join(command(system, bench, target, args)))
                continue
            if not Path(f"dwug_{bench}/data").is_dir():
                raise SystemExit(f"Missing dwug_{bench}/data. Run bash prepare.sh first.")
            folder.mkdir(parents=True, exist_ok=True)
            # The evaluator appends. Only replace a previous run after this one succeeds.
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                output = Path(temp) / target.name
                cmd = command(system, bench, output, args)
                print(shlex.join(cmd), flush=True)
                subprocess.run(cmd, check=True, env=dict(os.environ, CC_SEED_OFFSET=str(args.seed)))
                output.replace(target)
            print(f"Wrote {target}")


def cc_jsd(args):
    if not args.report_only:
        run(args)
    if args.dry_run:
        return
    for label, benches in (("JSD", BENCHES[:7]), ("COMPARE", BENCHES[7:])):
        values = []
        for bench in benches:
            path = Path("runs/full") / args.system / f"{bench}.tsv"
            value = scores(path)[bench, TASKS[2]]
            values.append(value)
            print(f"{bench}  {value:.3f}")
        print(f"{label} mean  {statistics.mean(values):.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True)
    view = subs.add_parser("report", help="print saved results or fresh full-benchmark runs")
    view.add_argument("--runs", action="store_true")
    view.add_argument("--system", choices=SYSTEMS)
    view.add_argument("--bench", nargs="+", choices=BENCHES)
    view.set_defaults(func=report)
    subs.add_parser("seeds", help="summarize the five saved runs").set_defaults(func=seeds)
    cc = subs.add_parser("cc-jsd", help="run an earlier CC+JSD system and report both means")
    cc.add_argument("system", choices=("glossreader", "deepmistake"))
    mode = cc.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    cc.set_defaults(func=cc_jsd, seed=0, bench=None, words=None, vectorizer=None)
    job = subs.add_parser("run", help="run a system, defaulting to all ten benchmarks")
    job.add_argument("system", choices=(*SYSTEMS, "all"))
    job.add_argument("--bench", nargs="+", choices=BENCHES)
    job.add_argument("--words", help="comma-separated subset for a smoke test")
    job.add_argument("--seed", type=int, default=0, choices=range(5))
    job.add_argument("--cache-tag", help="separate judgment cache for a new experiment")
    job.add_argument("--vectorizer", help="alternative GlossReader YAML file")
    job.add_argument("--dry-run", action="store_true")
    job.set_defaults(func=run)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
