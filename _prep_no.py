#!/usr/bin/env python3
"""Prepare dwug_no12/dwug_no23 (fresh nor_dia_change clone) for read_data.

read_data('dwug_no*') expects:
  - {bench}/data_joint/data_joint.tsv  (lemma, identifier1, identifier2, judgment)
  - {bench}/clusters/{target}.tsv      (clone has clusters/opt/{target}.tsv)
  - {bench}/stats/stats_groupings.tsv  (clone has stats/opt/stats_groupings.tsv)
  - {bench}/data/{target}/uses.csv     (clone has uses.tsv; content is TSV either way)

Plain concat of per-word judgments.tsv, no 0-judgment filtering: en12/de12
judgments.csv keep their 0 ("cannot decide") rows too, so filtering only
Norwegian would break cross-benchmark consistency.
"""
import os
import shutil

import pandas as pd

for bench in ['dwug_no12', 'dwug_no23']:
    targets = sorted(os.listdir(f'{bench}/data/'))
    parts = []
    for t in targets:
        jf = f'{bench}/data/{t}/judgments.tsv'
        df = pd.read_csv(jf, sep='\t', quoting=3)
        if 'lemma' not in df.columns:
            df['lemma'] = t
        parts.append(df)
        uses_tsv = f'{bench}/data/{t}/uses.tsv'
        uses_csv = f'{bench}/data/{t}/uses.csv'
        if os.path.exists(uses_tsv) and not os.path.exists(uses_csv):
            shutil.copyfile(uses_tsv, uses_csv)
        src_cl = f'{bench}/clusters/opt/{t}.tsv'
        dst_cl = f'{bench}/clusters/{t}.tsv'
        if os.path.exists(src_cl) and not os.path.exists(dst_cl):
            shutil.copyfile(src_cl, dst_cl)
    joint = pd.concat(parts, ignore_index=True)
    os.makedirs(f'{bench}/data_joint', exist_ok=True)
    joint.to_csv(f'{bench}/data_joint/data_joint.tsv', sep='\t', index=False)
    src_st = f'{bench}/stats/opt/stats_groupings.tsv'
    dst_st = f'{bench}/stats/stats_groupings.tsv'
    if not os.path.exists(dst_st):
        shutil.copyfile(src_st, dst_st)
    print(f'{bench}: {len(targets)} targets, {len(joint)} judgment rows '
          f'({(joint.judgment == 0).sum()} zeros kept)')
print('DONE')
