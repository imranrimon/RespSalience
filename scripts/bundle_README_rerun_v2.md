# RespSalience: clean-outer rerun (rerun v2), weights, predictions and protocol

Archive for *Detecting Fast Breathing in Children: Decision-Aware Read-Outs for Camera-Based Tachypnea
Screening* (submitted to IEEE JBHI). It holds the outputs of the leakage-isolated rerun reported in the paper:
fold-specific flow extractors, cut-offs fitted on nested inner folds, and an analysis protocol frozen before any
test result. The outputs of the earlier pipeline remain in the previous version of this record
(DOI 10.5281/zenodo.22657054). Code: <https://github.com/imranrimon/RespSalience>.

**This is research software and not a medical device.** It has not been cleared by any regulatory authority and
must not inform the care of an individual patient. Tachypnea is a screening sign, not a diagnosis. See `NOTICE`.

## Contents

| Part | What it holds |
|---|---|
| `results/` | The frozen analysis protocol and model configurations (`analysis_protocol_frozen.yaml`, `*_config_frozen.yaml`), the dated addendum protocols (`addendum_protocols/`), every addendum's outputs, the deviation log (`deviations_and_failed_checks.md`), the results manifests (`results_manifest*.csv`, `paper/`), run metadata and checksums, and the per-fold and ensemble predictions (`predictions/`, `addendum_*/`). |
| `weights_respsalience/` | RespSalience and same-input regressor checkpoints: the 30 primary fits (`primary/outer{k}/seed{s}`), the regressor (`reghead/`), the fits on PRISM-Breath's training children (`matched85/`), the held-out-site fits (`loso/`), the 120 inner-fold fits that set the cut-offs (`inner/`), the repeat fits, and the camera-cohort addenda (A7 outer, A16, A18, A21, A22). Each fit folder has its `DONE.json` record and test predictions. |
| `weights_prism/` | PRISM-Breath: the registered 12-s fits (seed 42 in `prism_clean/`, seeds 43 to 47 in `prism_clean_seeds/`), the held-out-site fits (`prism_loso/`) and addendum A20's 57.6-s fits (`a20_prism_full/`); pretraining and training checkpoints for each. |
| `weights_extractors/` | The final-epoch weights of all 28 fold-specific flow extractors (5 outer, 20 inner, 3 held-out-site), with each extractor's provenance record. Signals were extracted with these final-epoch weights; each file's SHA-256 was checked against its provenance record when this archive was built. |
| `MANIFEST.csv` | Size, SHA-256 and source path of every file. |
| `recompute_headline.py` | Recomputes the paper's headline AUROCs and rate errors from the prediction files (numpy and pandas only). |

Each part is also provided as a separate zip.

## Reproducing the headline numbers

```
python recompute_headline.py
```

| Model | AUROC | MAE (breaths/min) |
|---|---|---|
| RespSalience, six seeds | 0.961 | 3.99 |
| PRISM-Breath, seed 42 | 0.865 | 5.70 |
| PRISM-Breath, six seeds (A1) | 0.887 | 5.32 |
| Same-input regressor, six seeds (A1) | 0.943 | 3.70 |
| RespSalience on 12 s (A18) | 0.914 | 5.22 |
| PRISM-Breath on 57.6 s (A20) | 0.936 | 4.08 |
| RespSalience on flow and intensity (A22) | 0.964 | 4.08 |

Paired tests, intervals and every other number are produced by the analysis scripts in the code repository
(`scripts/rerun_v2/`), which read these files; `results/paper/table_cells.csv` maps manuscript numbers to their
sources.

## Loading a checkpoint

RespSalience files (`resp_salience_final.pt`) are dictionaries with `encoder_state_dict`, `head_state_dict` and
`config`. The config holds the rate grid (`bins_bpm`, 6 to 90 breaths/min in 0.5 steps), the sampling rate (25 Hz),
the window (1,440 samples, 57.6 s), the band-pass (0.1 to 1.7 Hz), the seed, the fold and the SHA-256 of the
training-ID set. Build the model with `scripts/rerun_v2/rv2_train_salience.py` from the code repository. The
tachypnea score is the normalized salience mass at or above the WHO age threshold (60 breaths/min under 2 months,
50 from 2 to 12 months, 40 from 12 to 59 months). Regressor files (`reghead_final.pt`) come from
`rv2_train_reghead.py`; PRISM-Breath files (`state_dict`, `config`) from `rv2_prism.py` and, for A20,
`rv2_addendum_a20.py`; extractor files from `rv2_extractor.py` (EfficientPhys architecture).

## Data and licenses

Code, weights and analysis outputs: MIT License (`LICENSE`). The prediction files list, for each child of
Pediatric-RR-332, the age, sex, recruitment site and expert-panel reference rate, reproduced under that dataset's
CC BY 4.0 license; cite the dataset (Mendeley Data, DOI 10.17632/72dd3rkttf.2) when you use them. No recording,
optical-flow signal or other dataset is included.

## Deliberately excluded

- Everything derived from the NCH Sleep DataBank, which is available only under PhysioNet credentialed access
  (addenda A4, A12 and A17, and the A4-pretrained models), and from ETNA (addendum A14). Their protocols are in
  `results/addendum_protocols/` and their results are reported in the paper's supplement.
- The multi-gigabyte inner-fold fits of addenda A7, A9 and A10 (their outputs are included), the intermediate
  extractor epochs, raw training logs, and file-level inventories of the raw data.

Absolute local and server paths were made relative when this archive was built, in text files and in the
metadata of the PRISM-Breath checkpoints (their `config` paths); every tensor of each rewritten checkpoint was
verified to be bit-identical to the original. `MANIFEST.csv` marks each such file (`paths_made_relative`) and gives
both its own SHA-256 and that of the original (`source_sha256`), which is the value recorded in the fits'
`DONE.json` files and in `results/checksums*.sha256`. Machine names appear only as hashes.
