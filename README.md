# RespSalience

**Decision-aware contactless tachypnea screening in children from RGB video.**

[![checks](https://github.com/imranrimon/RespSalience/actions/workflows/checks.yml/badge.svg)](https://github.com/imranrimon/RespSalience/actions/workflows/checks.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

Tachypnea, a respiratory rate at or above the World Health Organization (WHO) threshold for the
child's age (60 breaths/min before 2 months, 50 from 2 to 12 months and 40 from 12 to 60 months), is a
key sign in pediatric pneumonia screening. Camera-based respiratory models are usually judged by the
error of the estimated rate, but a screen has to make the decision. This repository holds the code for
the manuscript *Detecting Fast Breathing in Children: Decision-Aware Read-Outs for Camera-Based
Tachypnea Screening*.

**RespSalience** is a compact 1-D convolutional network that reads a 57.6-s optical-flow waveform and
predicts salience over 169 candidate rates from 6 to 90 breaths/min. The mean of the
normalized salience is the rate estimate, and the mass at or above the child's WHO threshold is the
tachypnea score. The read-out adds no parameters and needs no tachypnea labels; the same network
estimates the rate. Six seeds of 379,241 parameters each form the reported ensemble.

---

## Contents

- [Main results](#main-results)
- [What the results support](#what-the-results-support)
- [How the evaluation was built](#how-the-evaluation-was-built)
- [Reproducing the manuscript: the rerun pipeline](#reproducing-the-manuscript-the-rerun-pipeline)
- [Trained weights and outputs](#trained-weights-and-outputs)
- [Data access](#data-access)
- [Installation](#installation)
- [Repository layout](#repository-layout)
- [Intended use and limitations](#intended-use-and-limitations)
- [Citing this work](#citing-this-work)

## Main results

Pediatric-RR-332: one chest video of about 60 s for each of 332 children aged 0 to 59 months,
recorded in Bangladesh, with expert-panel reference rates; 84 children (25.3%) are tachypneic. Every
child is tested exactly once in five subject-disjoint folds.

**Full cohort.** RespSalience is the six-seed ensemble; PRISM-Breath is the pre-specified single-seed
flow-and-intensity regression comparator.

| AUROC (tachypneic/total) | PRISM-Breath | RespSalience | Difference [95% CI] |
|---|---|---|---|
| All (84/332) | 0.865 | **0.961** | +0.096 [0.059, 0.138] |
| Under 2 months (10/38) | 0.839 | **0.939** | +0.100 [0.005, 0.231] |
| 2 to 12 months (45/134) | 0.862 | **0.965** | +0.103 [0.046, 0.168] |
| 12 to 60 months (29/160) | 0.904 | **0.981** | +0.077 [0.036, 0.128] |
| Rate MAE (breaths/min) | 5.70 | **3.99** | |
| Sensitivity / specificity, WHO rule | 0.55 / 0.93 | **0.75** / 0.93 | |

The overall difference has paired DeLong p = 2.0 × 10⁻⁶. Under 2 months it was not significant
(p = 0.071); with 10 tachypneic infants, neither the test nor the bootstrap interval is reliable.

**Matched set** (298 children, 81 tachypneic), the children for whom all five published methods have
predictions. The published methods are scored by a logistic function of their rate margin, so their
AUROC depends only on how they rank that margin.

| Method | Tachypnea score | MAE ↓ | AUROC ↑ | Specificity at sensitivity 0.90 | WHO rule sensitivity / specificity |
|---|---|---|---|---|---|
| **RespSalience** | threshold mass | **4.06** | **0.961** | **0.876** | **0.741** / 0.935 |
| PRISM-Breath | tachypnea head | 5.85 | 0.869 | 0.608 | 0.556 / 0.926 |
| DeepPhys | rate margin | 5.62 | 0.777 | 0.078 | 0.716 / 0.945 |
| VIRENet | rate margin | 5.91 | 0.760 | 0.051 | 0.691 / 0.940 |
| EfficientPhys | rate margin | 6.10 | 0.755 | 0.046 | 0.642 / 0.935 |
| PhysFormer | rate margin | 6.65 | 0.734 | 0.207 | 0.469 / **0.954** |
| TS-CAN | rate margin | 6.15 | 0.726 | 0.060 | 0.630 / 0.935 |

Every method ranked children significantly worse than RespSalience (paired DeLong, all six
differences significant after Benjamini–Hochberg correction). At the WHO threshold itself the methods
were closer: the proportion of correct decisions differed significantly only from PRISM-Breath and
PhysFormer (exact McNemar, q = 0.023 each). VIRENet is the model class of the released AIRFlowNet code.

## What the results support

- **The comparison with PRISM-Breath is one of complete systems, not of architectures.** About half
  of the margin came from the input window: PRISM-Breath reads the central 12 s, RespSalience the full
  57.6 s. Retrained on PRISM-Breath's 12 s (post hoc, addendum A18), RespSalience reached 0.914
  (95% CI 0.881 to 0.943). That is still ahead of single-seed PRISM-Breath (+0.049, q = 0.011) but
  not significantly ahead of a six-seed PRISM-Breath ensemble (+0.026, 95% CI −0.004 to 0.058,
  q = 0.092). The longer input added 0.047 (95% CI 0.025 to 0.072).
- **On fixed weights, the read-out helps, but its margin over a same-input regressor is small.**
  Scoring by the threshold mass instead of the distribution's mean raised the AUROC from 0.914 to
  0.961 (+0.047, 95% CI 0.023 to 0.077; q = 0.0019), in each of the six seeds. Most of this gain came
  from ranking children of different age bands on one scale: within a band it was +0.016 (95% CI
  0.005 to 0.030; post hoc). Rescaling the margin by each band's interval half-width did not reproduce
  the mass (0.924, q < 0.001; post hoc, addendum A19), whereas a recalibration fitted per band on
  training children reached 0.946, 0.015 below the mass and not significantly so. A regressor with the
  same encoder and input reached 0.943 and the lowest rate error of any model (MAE 3.70 breaths/min);
  the mass led it by 0.018, not significantly (p = 0.081).
- **The advantage held under the registered robustness checks.** Each single RespSalience seed beat
  PRISM-Breath (range 0.914 to 0.954). Against six PRISM-Breath seeds (0.887), RespSalience led by
  0.074 (95% CI 0.039 to 0.114). With each recording site held out and both models retrained,
  extractors included, it reached 0.939 against 0.828 (+0.111, 95% CI 0.069 to 0.159) and led at every
  held-out site.
- **The gap over published methods is widest at high sensitivity.** At a sensitivity of 0.90,
  RespSalience kept a specificity of 0.876, against 0.608 for PRISM-Breath and at most 0.207 for the
  published methods.
- **Infants under two months remain unsolved.** The WHO rule on the rate estimate detected 2 of 10
  tachypneic infants; an age-specific cut point detected 6 of 10 at a specificity of 0.893, a paired
  difference that was not significant (p = 1.0). Until a method is validated in this band, the
  manuscript recommends referring every infant under two months for a manual count.
- **Triage by the score trades referrals for false alerts.** It sent 34.6% of children for further
  assessment against 47.9% for a rate interval (p = 8.1 × 10⁻⁷), but 34 of its 107 alerts were false,
  against 2 of the interval's 38 (post hoc). Both rules cleared 7 of the 84 tachypneic children. The
  saving came entirely from children aged 12 to 60 months.
- **The rate interval is conformal-style, with no coverage guarantee.** Its half-width comes from
  inner-fold residuals, which are applied around the outer model, so no finite-sample guarantee follows.
  It covered the reference rate in 0.82 of children overall, at a nominal 0.80.
- **The score is not a calibrated probability.** It ranked children well but was under-dispersed
  (calibration slope 1.64, 95% CI 1.35 to 2.15) and would need recalibration before use as a risk.

## How the evaluation was built

- **No test child influenced its own signal, model or cut-off.** The optical-flow extractor was
  retrained for every use: per outer fold (5 fits), per inner fold for nested threshold fitting (20) and
  per held-out site (3). A signal gate checked, before any model was trained, that every child's signal
  came from an extractor that had never seen that child.
- **Cut-offs were fitted by nested cross-fitting.** Each outer-training set was split into four inner
  folds; 20 extractors and 120 inner RespSalience models gave an out-of-fold score for every
  outer-training child, and the cut-offs fitted on these scores were applied unchanged to the outer
  test fold.
- **The analysis plan was frozen before any outer-test result existed.** Its primary test is the
  pooled AUROC difference between RespSalience and PRISM-Breath. Later analyses were frozen as dated
  addenda before they were run; those frozen after related results were known (A8R and A10 to A19) are
  marked post hoc. The plan was registered internally, not in a public registry.
- **The comparators.** PRISM-Breath is a regression model that we developed as a baseline
  representative of current fusion designs. It reads the central 12 s of the learned flow and a
  hand-crafted intensity signal: the mean grey level of a fixed central region covering the chest and
  abdomen, band-passed to 0.20 to 1.30 Hz. Its code calls this channel *depth*, but no depth model is
  involved, and its audio input is a constant zero. The earlier manuscript in `manuscript/` describes
  these two channels as Depth Anything V2 depth and an audio spectrogram; both descriptions are wrong,
  and no reported number depended on them (supplement, Section S2-D).
  `scripts/verify_prism_intensity_channel.py` runs the supplement's checks on the stored signals and,
  with `--reextract`, re-runs the extractor on the original videos. The published methods
  (DeepPhys, TS-CAN, EfficientPhys, VIRENet and PhysFormer) were trained with the AIR-400 code or the
  rPPG-Toolbox and were not retrained for the rerun.
- **An earlier version of this work** used one flow extractor trained on the whole cohort. None of its
  results is used in the manuscript's main analyses; the supplement reports a few of them where no clean
  equivalent exists, each labeled historical.

## Reproducing the manuscript: the rerun pipeline

Everything in the manuscript comes from the clean-outer rerun in [`scripts/rerun_v2/`](scripts/rerun_v2).
It needs the datasets (see [Data access](#data-access)) and a CUDA GPU, and it was developed and run
on Windows.

**Inputs the rerun expects.**

- The Pediatric-RR-332 videos and the dataset's clinical metadata file, under `data/`.
- The coarse-to-fine optical-flow cache of the body region and the five outer folds, both built by
  the earlier pipeline ([`docs/REPRODUCTION.md`](docs/REPRODUCTION.md), sections 1 and 2;
  `scripts/make_kfold_manifests.py`).
- PRISM-Breath's intensity signal (`data/pedrr_signals_v3`).
- The AIR-400 code under `external/air-400`. Vendored third-party code is not redistributed here;
  obtain it from its authors.
- Machine-specific settings are in `scripts/rerun_v2/rv2_common.py`. The output root is
  `outputs/rerun_cleanouter_v2/`. Child jobs run under the interpreter that starts the scripts; set
  `RV2_PYTHON` to use a different one.

**Frozen files.** The rerun reads four frozen files from the output root,
`outputs/rerun_cleanouter_v2/`: `analysis_protocol_frozen.yaml`, `extractor_config_frozen.yaml`,
`respsalience_config_frozen.yaml` and `prism_config_frozen.yaml`. They were frozen on 2026-11-20 and
added to this repository unchanged on 2026-12-13. Their SHA-256 checksums equal those the run recorded,
and the protocol's matches the prefix (`f70ffb29`) cited in every addendum from A1 on. The dated addenda,
`analysis_protocol_addendum_A*.yaml`, are in `scripts/rerun_v2/`.

**Running it.** The P0 audit and the inner folds come first; a serial driver then runs every stage in
order.

```bash
python scripts/rerun_v2/rv2_p0_audit.py           # inventory, outer-fold manifest, newborn age corrections
python scripts/rerun_v2/rv2_make_inner_folds.py   # freeze the four inner folds of each outer fold
python scripts/rerun_v2/rv2_steps.py plan         # numbered steps, live status, evidence on disk
python scripts/rerun_v2/rv2_steps.py run --dry-run
python scripts/rerun_v2/rv2_steps.py run --foreground       # or `launch` to detach (Windows WMI)
python scripts/rerun_v2/rv2_steps.py approve H1 --note "outer signal gate reviewed"
python scripts/rerun_v2/rv2_addendum_a18.py --part 1        # A18 runs outside the driver
python scripts/rerun_v2/rv2_addendum_a18.py --part 2        # A18 window-matched retrain (GPU)
python scripts/rerun_v2/rv2_addendum_a19.py --part run      # A19 (CPU)
```

The driver runs one step at a time and counts a step as done only from evidence on disk, so a relaunch
resumes where the work stopped. GPU stages go through `rv2_runner.py`, which waits for a quiet GPU and
enough free host memory and stops at the first failure. Nothing is overwritten.

| Steps | What they do |
|---|---|
| S01, S02, H1 | Outer extractors, the outer signal gate, then a review hold: no model trains before `approve H1` |
| S03 | Outer models: RespSalience (primary, repeat, matched training data) and PRISM-Breath |
| S07–S09, S28 | Frozen outer analysis, spectral-peak test, matched-set benchmark, WHO-rule McNemar tests (A6) |
| S13–S17 | Inner extractors, inner signal gate, inner RespSalience models, frozen nested analysis (operating points, triage, intervals) and A1's nested part |
| S04–S06, S10–S12, S18–S27, S29–S32, S34–S48 | Addenda A1 to A17 |
| S33 | Manuscript tables and figures, and the central results manifest (`rv2_paper.py`) |

**Addenda.** Each addendum was written, tested on synthetic stand-ins, frozen and committed before it
read any real result it reports. A1 to A9 were frozen before any outer-test result existed; A8R and A10
to A19 are post hoc.

| ID | Question | Frozen | Analysis script |
|---|---|---|---|
| A1 | Read-out on fixed weights, regression-head ladder, failure table, two-level bootstrap, borderline labels, six-seed PRISM-Breath | before | `rv2_addendum.py` |
| A2 | Detectable difference beside every test; movement leakage | before | `rv2_addendum_a2.py` |
| A3 | Leave-one-site-out retraining | before | `rv2_addendum_a3.py` |
| A4 | Pretraining on NCH belt windows | before | `rv2_addendum_a4.py` |
| A5 | Positive controls, decision curve, nine heads on frozen encoders | before | `rv2_addendum_a5.py` |
| A6 | WHO-rule McNemar tests on the matched set | before | `rv2_addendum_a6.py` |
| A7 | Extended model selected on inner folds | before | `rv2_addendum_a7.py` |
| A8 | External rate check on AIR-125 and AIR-400 | before | `rv2_external_air.py` |
| A8R | Recovery of the clips lost to chunking | post hoc | `rv2_external_air_recover.py` |
| A9 | Linear training-group attribution | before | `rv2_addendum_a9.py` |
| A10 | Leave-one-group-out contributions | post hoc | `rv2_addendum_a10.py` |
| A11 | Model check of A5.1; calibrated detectable difference | post hoc | `rv2_addendum_a11.py` |
| A12 | Mechanism: theory, reliability profile, dose-response | post hoc | `rv2_addendum_a12.py` |
| A13 | Clinical framing, imperfect reference, published comparators | post hoc | `rv2_addendum_a13.py` |
| A14 | Blind replication of A12 on ETNA neonates | post hoc | `rv2_addendum_a14.py` |
| A15 | Youngest-band decision rules on the inner folds (exploratory) | post hoc | `rv2_addendum_a15.py` |
| A16 | Speed augmentation on the inner folds (exploratory) | post hoc | `rv2_addendum_a16.py` |
| A17 | Repaired mechanism test; misspecification test | post hoc | `rv2_addendum_a17.py` |
| A18 | Review checks on registered outputs; window-matched retrain | post hoc | `rv2_addendum_a18.py` |
| A19 | Threshold mass against margins rescaled by age band: is the read-out gain only a matter of putting the bands on one scale? | post hoc | `rv2_addendum_a19.py` |

The supplement (Section S8) gives each addendum's result and lists every deviation and failed check.

## Trained weights and outputs

The rerun's weights, per-fold predictions, frozen protocol, addenda, deviation log and file manifest
are archived on Zenodo at [10.5281/zenodo.25781758](https://doi.org/10.5281/zenodo.25781758). The
archive includes each child's Pediatric-RR-332 labels (age, sex, site and reference rate) beside the
predictions, as that dataset's CC BY 4.0 license permits, and no recordings. Its `recompute_headline.py`
recomputes the headline AUROC and MAE values from the archived predictions.

The Zenodo archive [10.5281/zenodo.22657054](https://doi.org/10.5281/zenodo.22657054) holds the
outputs of the earlier pipeline, whose extractor was trained on the whole cohort. Its results are
superseded, and the manuscript's main analyses do not use them.

## Data access

No dataset is redistributed by this repository. Each remains under its provider's terms.

| Dataset | Role in the manuscript | Access |
|---|---|---|
| Pediatric-RR-332 | screening cohort | Mendeley Data, [10.17632/72dd3rkttf.2](https://doi.org/10.17632/72dd3rkttf.2) |
| AIR-125, AIR-400 | rate check only (no tachypnea) | from the original providers |
| NCH Sleep DataBank | contact-belt mechanism tests | PhysioNet, credentialed access |
| ETNA | neonatal mechanism replication | Dryad, [10.5061/dryad.1c59zw3vb](https://doi.org/10.5061/dryad.1c59zw3vb) |

The Pediatric-RR-332 reference rate comes from a video expert panel. Two readers, masked to each other
and to the bedside count, counted each video, and counts within 2 breaths/min were averaged; otherwise
further readers counted until a pair agreed.

## Installation

`environment.yml` is the authoritative pinned specification (it is UTF-16 encoded).
`requirements.txt` is a minimal pip subset for analysis-only use.

```bash
git clone https://github.com/imranrimon/RespSalience.git
cd RespSalience
conda env create -f environment.yml
conda activate resp_env
```

Training needs a CUDA build of PyTorch. Scripts resolve paths relative to the repository root, so run
them from the root.

## Repository layout

```
scripts/rerun_v2/     the clean-outer rerun behind the manuscript: driver, runner, extractors, models,
                      frozen analysis, the dated addenda (A1-A18) and paper production
scripts/              earlier-pipeline entry points; train_resp_salience_ssl.py defines the RespSalience
                      encoder and salience head used by the rerun
src/                  importable package: PRISM-Breath (core/prism_breath_model.py), signal processing,
                      datasets, WHO thresholds
manuscript/           LaTeX sources of the earlier manuscript (checked by CI)
docs/                 pipeline documentation, runbooks, design notes
tools/                manuscript consistency and claim-audit checks run by CI
external/             vendored third-party code; gitignored, not redistributed
```

`data/`, `outputs/` and `external/` are gitignored: datasets, checkpoints and vendored code are not
part of this repository.

The live-inference demo (`pipeline.py`, the Streamlit dashboard and the FastAPI service) predates the
manuscript and does not run RespSalience. `scripts/verify_manuscript_claims.py` checks the earlier
manuscript in `manuscript/`, not the rerun.

## Intended use and limitations

This is a **research artifact, not a medical device.** It has not been cleared or approved by any
regulatory authority and must not be used to inform care for an individual patient. Tachypnea is a
screening sign, not a diagnosis of pneumonia.

- **One cohort, internal validation only.** All screening results come from 332 children at three
  sites in one country. The held-out sites belong to the same population, the external infant videos
  contain no tachypnea, and the NCH and ETNA data test a mechanism rather than the camera model. A
  second camera cohort with genuine tachypnea is the main missing validation.
- **Infants under two months are not reliably detected** by any rule tested; refer them for a
  manual count.
- **Selected recordings.** Videos without reader agreement were excluded from the dataset release,
  the children were calm, and children with danger signs were excluded, so performance may be
  optimistic for unselected practice. Skin tone was not recorded.
- **The reference is read from the chest motion that the model also observes**; an independent
  physiological reference would strengthen the conclusions.
- **RespSalience was conceived on this cohort** with the earlier whole-cohort extractor. The rerun
  removed test-child leakage from its signals, models and cut-offs, but not the influence of these
  children on its design.
- **The salience grid ends at 90 breaths/min**, so one child breathing at 96.5 breaths/min lies above
  it.

## Citing this work

The accompanying manuscript is not yet published; please cite the software metadata in
[`CITATION.cff`](CITATION.cff) in the meantime. GitHub renders a formatted citation from that file
under *Cite this repository*.

## License

[MIT](LICENSE): permissive, attribution-only, commercial use permitted.

[`NOTICE`](NOTICE) records three things the license does not restrict but that you need to know: this
is **not a medical device**; **no dataset is licensed by this repository** (each remains under its
provider's own terms, including credentialed access); and `external/` holds vendored third-party code
under its original authors' licenses.

## Contact

Muhammad Imran Hossain — Texas Christian University — <imran.hossain@tcu.edu>
