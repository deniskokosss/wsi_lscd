# QUEST-WSI

Code and evaluation results for word sense induction and lexical semantic change detection.[^iscs]

> Anonymous. [Untitled manuscript]. Unpublished.

GlossReader scores pairs of word usages. QUEST-WSI spends up to 100 Qwen3.5-9B judgments per target word to select a clustering threshold and correct individual similarities. Correlation clustering induces senses, and Jensen–Shannon distance measures the change in their frequencies between periods.

## Main results

| System | AnnotRI@2.5 ↑ | ARI ↑ | Spearman ρ ↑ |
|---|---:|---:|---:|
| GlossReader CC+JSD | 0.801 | 0.417 | 0.749 |
| Edge correction only | 0.817 | 0.478 | 0.784 |
| Threshold selection only | 0.818 | 0.481 | 0.791 |
| **QUEST-WSI-JSD** | **0.832** | **0.541** | **0.823** |

Each benchmark receives equal weight. AnnotRI and ρ average ten benchmarks. ARI averages the seven with gold sense clusters. For the three Russian benchmarks the reference measures similarity, so the paper reports the magnitude of ρ.

## Reproduce the tables

With Python 3.10 or later, run the following from the repository root. These commands use the [saved evaluation rows](results/) and require no model downloads or GPU.

```bash
python reproduce.py report
python reproduce.py seeds
python -m unittest
```

The [reproduction guide](REPRODUCE.md) covers the data, model setup, a CPU smoke test, the complete ten-benchmark run, and the ablations. The evaluator lives in [src/summer_wsi_eval.py](src/summer_wsi_eval.py). See [acknowledgments](ACKNOWLEDGMENTS.md) for the upstream projects and references.

[^iscs]: ISCS 2026 reported Qwen ρ = 0.845 on the seven benchmarks with gold clusters. The current runs give 0.824 on that same subset. We reran English, Chinese and both Norwegian benchmarks because the original runs were unavailable. The new runs used fresh sampled judgments and fixed clustering seeds.
