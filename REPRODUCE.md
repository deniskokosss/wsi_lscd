# Reproducing QUEST-WSI-JSD

Run commands from the repository root. For the main system, use `quest`. It combines threshold selection with edge correction and uses Qwen3.5-9B in reasoning mode. For the [earlier CC+JSD papers](#earlier-ccjsd-papers), install the environment in step 2 and go directly to the section below.

## 1. Check the paper tables without inference

```bash
python reproduce.py report
python reproduce.py report --system quest --bench en12 de12 sv12 zh12 es12 no12 no23
python reproduce.py seeds
```

The first command rebuilds Tables 1 and 5 from the evaluator rows in [results](results/). The second restricts the mean to the seven datasets with sense labels. The third computes Table 2 from five clustering seeds, using sample standard deviations. These commands use only the Python standard library.

| Evaluator task | Paper metric | Aggregation |
|---|---|---|
| `wsi-human_rand_score@2.5` | AnnotRI@2.5 | Agreement with pair annotations, averaged by target word |
| `wsi-adjusted_rand_score` | ARI | Adjusted Rand index for the seven benchmarks with sense labels |
| `lsc_gc_jsd` | Spearman ρ | Correlation of predicted change with the benchmark reference. Take the absolute value on ru12, ru13 and ru23 because COMPARE measures similarity. |

The report takes the arithmetic mean of the available benchmark scores, each stored to three decimal places. Russian ARI is omitted. The `rows` field counts evaluated pairs and does not weight the mean.

## 2. Install the evaluation environment

Use Linux or WSL with Python 3.10, Git, curl and Bash. The evaluation environment and the model server use separate PyTorch installations. The following setup runs GlossReader on CPU so the server can use the GPU.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install --no-deps mlrose==1.3.0
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
```

The requirements include scikit-learn and six. Installing mlrose separately avoids its obsolete `sklearn` package dependency. Use the bundled [correlation clustering solver](src/correlation_clustering.py) to preserve deterministic annealing seeds.

## 3. Prepare the inputs

```bash
bash prepare.sh en    # English and GlossReader for a first run
bash prepare.sh all   # add the other nine benchmarks for the full study
```

The script downloads the [GlossReader checkpoint](https://zenodo.org/records/10829956) to `ckpt/glm_semcor.ckpt` (4.48 GB), checks its SHA-256, and installs NLTK punkt. Transformers fetches `xlm-roberta-large` on first use. Allow additional disk space for the base encoder and the Qwen weights. Use `bash prepare.sh data` for datasets alone.

| Benchmark | Source and local mapping |
|---|---|
| en12, de12, sv12 | [English](https://zenodo.org/records/7387261), [German](https://zenodo.org/records/7441645), [Swedish](https://zenodo.org/records/7389506) |
| es12, zh12 | [Spanish](https://zenodo.org/records/6433667), [ChiWUG](https://zenodo.org/records/10023263) |
| no12, no23 | [NorDiaChange](https://github.com/ltgoslo/nor_dia_change), subsets 1 and 2. [Preprocessing](_prep_no.py) concatenates per-word judgments, keeps zero judgments and copies the optimal clusters and statistics. |
| ru12, ru23, ru13 | [RuShiftEval](https://github.com/akutuzov/rushifteval_public), `durel/rushifteval1`, `2` and `3` respectively |

Each benchmark lives in `dwug_<code>/`. The two Git data sources are pinned in [prepare.sh](prepare.sh) to the revisions checked for this release. The original run logs did not specify Git revisions. The script reuses existing data directories. Start in a clean clone if you have modified the data.

## 4. Test GlossReader and clustering

```bash
python reproduce.py run baseline --bench en12 --words chef_nn,graft_nn,tip_vb
```

Check `runs/smoke/baseline/en12.tsv`. A three-word CPU run gave 3,407 pairs, AnnotRI 0.815, ARI 0.500 and ρ 0.500. A rank correlation on three words only checks the pipeline. For the full English baseline, omit `--words`. The paper reports 0.791 / 0.277 / 0.883 on 46 words.

## 5. Serve Qwen in a second terminal

Use a CUDA-capable GPU and a compatible driver. The study used one RTX 5090. The vLLM reasoning parser separates intermediate reasoning from the numeric answer.

```bash
python3.10 -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install vllm==0.26.0
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve Qwen/Qwen3.5-9B \
  --served-model-name Qwen/Qwen3.5-9B --reasoning-parser qwen3 \
  --max-model-len 32000 --max-num-seqs 128 --gpu-memory-utilization 0.88 \
  --host 127.0.0.1 --port 8000
```

Keep the server running. In the first terminal, `curl -f http://127.0.0.1:8000/v1/models` should list `Qwen/Qwen3.5-9B`. No external API key is required.

## 6. Run the study

In the evaluation environment, start with English or run the entire study. The full command runs the baseline, QUEST-WSI-JSD, threshold-only and edges-only in sequence.

```bash
python reproduce.py run quest --bench en12
python reproduce.py report --runs --system quest --bench en12
```

The English reference is **0.825 / 0.370 / 0.898**. To run just the main method across all ten benchmarks, use `python reproduce.py run quest`. For all four systems use the following commands.

```bash
python reproduce.py run all
python reproduce.py report --runs
```

The paper estimates 37.4 GPU-hours for the main system across ten benchmarks and 1.7 GPU-hours for the baseline (Table 4). Running GlossReader on CPU changes wall time. For GPU GlossReader, install the matching CUDA build of PyTorch and add `--vectorizer src/conf/vectorizer/glm.yaml`. Ensure sufficient free memory alongside vLLM.

The launcher writes one TSV per benchmark under `runs/full/<system>/`. Repeating a run replaces its TSV after success. Use `--dry-run` to inspect the exact evaluator commands. To rerun only a missing benchmark, specify `--bench` and its code.

### Main configuration

* [GlossReader and CC](src/conf/clusterer/correlation_clustering_glm2.yaml) use normalized L1 distance, similarity `1 − distance` and a starting threshold of 0.259.
* The [5.5 cut](src/conf/wic_llm/q35_b100_g20_bayes_rv_cc55.yaml) applies to en12, zh12, no12 and no23. The [7.5 cut](src/conf/wic_llm/q35_b100_g20_bayes_rv_cc75.yaml) applies to de12, sv12, es12 and all Russian benchmarks. These are boundaries on Qwen’s 0–10 scale.
* Qwen uses temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5 and up to 8,192 generated tokens. The YAML files include the prompt.
* The budget is 100 judgments per word. Threshold selection uses up to three batches of 20, a gate deviation of four, 57 grid points from 0.15 to 0.43, prior σ = 0.06 and a 90% interval stopping width of 0.05. Edge correction reserves a fraction of 0.33 for repeat judgments.
* `threshold` disables edge correction. `edges` keeps the starting threshold fixed. Table 5 reports these separately.

### Caches and variability

The release includes aggregate evaluator rows. Original pair-level Qwen judgments, corpora and model weights are excluded. Fresh sampled judgments can change both the selected pairs and the final scores. The saved rows reproduce the tables exactly. A new inference run can differ.

The evaluator appends judgments under `scores/dwug_<code>/wic_llm_active_cache.jsonl`. Rerunning the same command reuses votes in order. Keep the same cache for the main run and ablations. Use `--cache-tag trial2` for independent sampling or a changed prompt or model. Only run one writer per cache. If logs show `API failures`, restore the server and rerun the affected benchmark so missing votes are collected.

### Additional checks

For Table 2, the main run uses seed offset 0. Run the following after it to vary the clustering streams while sharing the Qwen cache. New pairs may still require the server.

```bash
for k in 1 2 3 4; do
  python reproduce.py run baseline --bench en12 ru23 --seed "$k"
  python reproduce.py run quest --bench en12 ru23 --seed "$k"
done
```

For the held-out agreement estimates in Table 3, run `mkdir -p runs` followed by `CEIL_OUT=runs/ceiling python _ceiling_nonru.py`. Compare `runs/ceiling_by_bench.tsv` with [the reference summary](results/ceiling_nonru_by_bench.tsv). The procedure uses 12 splits at each of three training densities. [Per-benchmark cost estimates](results/p16-cost.tsv) give the token and time breakdown for Qwen.

## Earlier CC+JSD papers

Both experiments run on ten benchmarks without Qwen or vLLM. Each command prints per-benchmark Spearman scores and two means, one for the seven JSD benchmarks and one for the three Russian COMPARE benchmarks.

### Automatic Systems with Word Sense Induction for Lexical Semantic Change Detection

Use [GlossReader](src/conf/vectorizer/cpu/glm.yaml) with the [glm2 configuration](src/conf/clusterer/correlation_clustering_glm2.yaml).

```bash
bash prepare.sh all
python reproduce.py cc-jsd glossreader
```

Table 2 reports **0.74 JSD** and **0.72 COMPARE**. The [saved GlossReader rerun](results/baseline.tsv) with the current data preparation and fixed clustering seeds gives 0.752 and 0.743. The exact original run is unavailable.

### Selecting and Controlling Sense Granularity for Lexical Semantic Change Detection

Use [DeepMistake](src/conf/vectorizer/dm_enrues.yaml) with the [dm2 configuration](src/conf/clusterer/correlation_clustering_dm2.yaml). The setup command prepares all ten datasets, installs DeepMistake and downloads the [multilingual checkpoint](https://zenodo.org/records/6562280). The default configuration uses CUDA. On a compatible NVIDIA system, replace the CPU build from step 2 as shown below.

```bash
python -m pip install --upgrade torch==2.7.0+cu128 --index-url https://download.pytorch.org/whl/cu128
bash prepare.sh deepmistake
python reproduce.py cc-jsd deepmistake
```

Table 1 reports **0.79 JSD** and **0.75 COMPARE**. The English and German scores are 0.81 and 0.91. These are comparison targets from the paper. The original DeepMistake predictions are unavailable.

Both commands save new TSVs in `runs/full/<system>/`. Append `--report-only` to print the means again without rerunning the models.
