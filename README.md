# Do Zero-Shot LLM Classifiers Agree with Themselves Across a Label Hierarchy?

Code, prompts, per-item model outputs and analysis scripts for the paper:

> Sawan Rai, Davuluri Bhanu Prakash. *Do Zero-Shot LLM Classifiers Agree with Themselves Across a Label Hierarchy? A Noise-Anchored Coherence Audit.* Submitted to *Machine Learning and Knowledge Extraction* (MDPI), 2026.

## What this study does

Large language models (LLMs) are often used as zero-shot classifiers over hierarchical label sets. They are asked either **top-down** (choose the parent, then the child) or **directly** (choose from the full list of leaf labels). This repository measures how often the two routes agree when they are applied to the same model, and whether that disagreement exceeds what the direct route produces on its own when its options are reordered.

We define three coherence tests, each with a target of zero violations:

| Test | Question |
|---|---|
| **T1** child → parent | Is the parent of the directly chosen leaf the same as the parent chosen top-down? |
| **T2** order invariance | Does the answer stay the same when the options are shuffled? |
| **T3** irrelevant option | Does the parent stay the same when an unchosen option is removed? |

T1 is compared with two references: the model's own **resampling noise** (the noise anchor) and the **permutation disagreement** of the direct route (two independent permutations of the same direct prompt, on the same items). A **competence gate** reports separately the runs in which the direct route fails the task.

**Main findings for the five runs that pass the gate:**
- **Disagreement:** the two routes disagree on the top-level category for 21–68% of items. This is above sampling noise (14.8–48.7 points at T = 0.7; 12.2–41.5 points at T = 1.0).
- **Against the permutation baseline:** the excess holds clearly only for DBpedia with Qwen2.5-7B (+14.8 points against the grouped baseline; +8.0 against the pooled baseline). It is partial for DBpedia with Qwen2.5-3B and absent for Amazon with Qwen2.5-7B.
- **Confidence:** the routes still disagree on 17–62% of items when the top-level probability is at least 0.99.
- **Which route is correct:** when the routes disagree, the direct route is the correct one in 25–59% of cases.
- **Error signal:** in the gated runs, cross-route disagreement improves error-detection AUROC over confidence alone by 2.9–9.5 points. Its practical gain is modest: 2.0–6.8 accuracy points at 50% coverage and 0.5–2.0 points at 80% coverage.

## Repository structure

```
.
├── code/
│   ├── hier_wk2.py          # main experiment script (run / topup / analyse)
│   ├── hier_kill.py         # pilot script (week 1; Amazon, two Qwen models)
│   └── revision/            # analyses added in the revision (see "Revision analyses")
│       ├── perm_extra.py                 # extra direct-route permutations (same items)
│       ├── temperature_sensitivity_T1.0.ipynb  # sampled noise at T = 1.0 (Kaggle)
│       ├── ci_flag.py                    # bootstrap intervals for the error-signal table
│       ├── aggregate_majority.py         # majority vote over three permutations
│       └── noise_T1.0.py                 # N1 and ND at T = 0.7 and T = 1.0, and the excess
├── notebooks/
│   ├── 01_pilot_week1.ipynb         # pilot run (Kaggle)
│   ├── 02_main_runs.ipynb           # main runs: 4 models x 2 taxonomies (Kaggle)
│   └── 03_topup_resampling.ipynb    # resampling on the grouped-shuffled layout + Phi/Amazon re-run
├── analysis/
│   ├── final_analysis.py    # merges main + top-up results -> results/final/final_metrics.*
│   ├── extra_analysis.py    # path decoder, reconciliation, oracle, selective-accuracy curves
│   └── make_figures.py      # all paper figures -> figures/
├── results/
│   ├── pilot/               # pilot outputs (per-item JSON + summary)
│   ├── main/                # main-run outputs, one *_rows.json per model x taxonomy
│   ├── topup/               # grouped-shuffled resampling (*_topup.json) and amazon_phi_rows.json
│   ├── final/               # final metrics, decoder results and curves used in the paper
│   └── revision/            # outputs of the revision analyses
│       ├── permutations/    # direct-route permutation outputs (seeds 2024, 2025, 2026)
│       ├── temperature_T1.0/  # grouped-shuffled samples at T = 1.0 (five gated runs)
│       └── tables/          # CSV outputs of the revision scripts
├── figures/                 # paper figures (600 dpi PNG)
├── requirements.txt
├── LICENSE
└── CITATION.cff
```

## Data

The datasets are **not redistributed** here. Download them from Kaggle; in a Kaggle notebook, add them as inputs:

| Taxonomy | Levels used | Source |
|---|---|---|
| Amazon product reviews | 6 → 64 classes (`Cat1`, `Cat2`) | [kashnitsky/hierarchical-text-classification](https://www.kaggle.com/datasets/kashnitsky/hierarchical-text-classification), `val_10k.csv` |
| DBpedia | 9 → 70 classes (`l1`, `l2`) | [danofer/dbpedia-classes](https://www.kaggle.com/datasets/danofer/dbpedia-classes), `DBPEDIA_test.csv` |

The scripts search `/kaggle/input/**` and then `./data/` for these files. Each taxonomy contributes 500 items, sampled with seed 13 and stratified by top-level class. Texts are truncated to 120 words.

The per-item outputs in `results/` contain only item indices, gold labels, predicted labels and option probabilities. They do not contain any dataset text.

## Models

| Tag | Model | Precision |
|---|---|---|
| `q7` | `Qwen/Qwen2.5-7B-Instruct` | 4-bit NF4 |
| `q3` | `Qwen/Qwen2.5-3B-Instruct` | FP16 |
| `phi` | `microsoft/Phi-3.5-mini-instruct` | FP16 |
| `olmo` | `allenai/OLMo-2-1124-7B-Instruct` | 4-bit NF4 |

None of these models requires a Hugging Face access request. All runs used a single NVIDIA T4 (16 GB) on Kaggle.

## Reproducing the paper

### Option A: re-analyse the released outputs (no GPU, about one minute)

```bash
pip install -r requirements.txt
python analysis/final_analysis.py     # prints all metrics; writes results/final/final_metrics.{json,csv}
python analysis/extra_analysis.py     # decoders, reconciliation, oracle, selective-accuracy curves
python analysis/make_figures.py       # regenerates figures/
```

These scripts reproduce `results/final/*` from the files in `results/main` and `results/topup`.

### Option B: re-run the experiments (GPU)

Run the notebooks on Kaggle with a T4 GPU and **Internet enabled**, adding both datasets as inputs:

1. `02_main_runs.ipynb`: set `DATA = "amazon"` and commit, then set `DATA = "dbpedia"` and commit again.
2. `03_topup_resampling.ipynb`: run once. It regenerates the same grouped-shuffled permutations from the seed and draws the resampling noise on that layout.

You can also run the script directly:

```bash
# one model x taxonomy
python code/hier_wk2.py run   --data dbpedia --model Qwen/Qwen2.5-7B-Instruct --tag dbpedia_q7 --four_bit 1
# resampling on the grouped-shuffled layout (same seed -> same permutations)
python code/hier_wk2.py topup --data dbpedia --model Qwen/Qwen2.5-7B-Instruct --tag dbpedia_q7 --four_bit 1
# quick summary of one or more runs
python code/hier_wk2.py analyse --tags dbpedia_q7 dbpedia_q3 --name dbpedia
```

Set `HK_OUT` to choose the output folder; the default is `/kaggle/working/hk2_out`. Add `--dry` to test the pipeline without a GPU, using a random stand-in model.

The script embedded in `02_main_runs.ipynb` is the version that produced `results/main`. `code/hier_wk2.py` is the same script with the `topup` command added; the `run` and `analyse` code paths are unchanged.

## Revision analyses

The revision added the following analyses. Run each from the repository root; each writes a CSV to `results/revision/tables/`.

```bash
python code/revision/ci_flag.py               # bootstrap intervals for the error-signal table
python code/revision/aggregate_majority.py    # majority vote over three permutations (three runs)
python code/revision/noise_T1.0.py            # N1 and ND at T = 0.7 and T = 1.0, and the excess
```

- `perm_extra.py` (run on Kaggle, as in the notebook header) produces the additional direct-route permutations in `results/revision/permutations/`.
- `temperature_sensitivity_T1.0.ipynb` (Kaggle) produces the grouped-shuffled samples at T = 1.0 in `results/revision/temperature_T1.0/`.

## Method details

- **Route A (top-down).** The level-1 and level-2 prompts list lettered options. The model's next-token distribution is restricted to the option letters and renormalised. Any vocabulary token that is the bare letter counts, with or without a leading-space marker. Parents with more than 26 children continue with `a`, `b`, …
- **Route B (direct).** All leaves are listed as numbered `parent > child` options, and the model generates greedily. Three list layouts are used: **canonical** (sorted), **grouped-shuffled** (block and within-block order permuted per item) and **fully shuffled**.
- **Noise.** The noise level is the larger of two estimates:
  - the analytic two-draw disagreement of the level-1 distribution at T = 0.7;
  - the pairwise parent disagreement among 4 direct-route samples at T = 0.7, on the same layout used for T1.
- **Permutation baseline.** Parent-level disagreement between independent permutations of the direct route on the same items. The grouped baseline uses grouped-shuffled pairs; the pooled baseline uses all within-type pairs.
- **Competence gate.** A run passes if its direct-route leaf accuracy on the grouped-shuffled layout is at least half of its top-down leaf accuracy. This gate was defined after the first full run, as described in the paper; all eight runs are reported.
- **Statistics.** All intervals are 95% percentile bootstrap intervals over items with 2000 resamples. Differences between methods use paired resampling.

### Output format (`*_rows.json`)

Each file contains `meta` (model, data, seed, taxonomy) and `rows`, with one entry per item:

| Field | Meaning |
|---|---|
| `gold1`, `gold2` | gold parent and child |
| `p1`, `p1_shuf` | level-1 option distribution (canonical order / shuffled, mapped back) |
| `p2` | level-2 distribution for every parent |
| `p2_shuf_top` | level-2 distribution under the predicted parent, shuffled |
| `drop_top` | level-1 prediction after removing one unchosen option |
| `flat`, `flat_gshuf`, `flat_fshuf` | direct-route answers `[parent, child]` for the three layouts (`null` if unparsed) |
| `flat_samp` | 4 direct-route samples (canonical layout) |
| `mass` | share of next-token probability on option letters |

The `*_topup.json` files add `gshuf_samp`, which holds 4 samples on the grouped-shuffled layout. The files in `results/revision/permutations/` contain `flat_gshuf2` and `flat_fshuf2` for each permutation seed.

## Known limitations

- The study covers two English taxonomies with two levels each, and four open models of 3–7B parameters.
- **Route asymmetry.** The routes differ in more than hierarchy. Route A scores letter probabilities over 6 or 9 classes; Route B generates a numeric identifier from 64 or 70 leaves. T1 therefore measures route, option count, identifier type and decoding together. Route B was not scored with the constrained letter procedure.
- **Permutation baseline.** Two or three independent permutations per run. Phi-3.5-mini has no permutation baseline. Majority-vote aggregation over three permutations was computed for three runs; a matched baseline for the aggregated answers was not computed.
- **Noise temperature.** The noise anchor is reported at T = 0.7 (primary) and T = 1.0 (sensitivity, five gated runs).
- On DBpedia, 78–84% of next-token probability falls on the option letters, compared with 95–100% on Amazon.
- For `amazon_phi`, the resampling noise uses the canonical layout, because this run was redone separately. It fails the competence gate.
- Gold labels are used as provided; they were not re-annotated.

## Citation

If you use this code or data, please cite the paper (see `CITATION.cff`). Citation details will be updated on publication.

## License

The code is released under the MIT License (see `LICENSE`). The datasets remain under the licences of their original providers on Kaggle.
