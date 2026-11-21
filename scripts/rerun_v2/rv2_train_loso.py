"""Addendum A3: leave-one-site-out RespSalience fits (3 held-out sites x seeds 0-5 = 18 fits).

Runs the frozen rv2_train_salience.one_fit() unchanged -- same network, grid, Gaussian target, preprocessing,
optimiser, 70 epochs, final-epoch weights, per-fit seeding, fail-fast signal loading and prediction schema -- with
only its fit plan swapped: train on the whole training pool of held-out site s (extr_opt + extr_mon), predict the
children of site s, signals from the site-s extractor (data/pedrr_signals_learned_loso/loso_{s}/), gate "loso".
Outputs: outputs/rerun_cleanouter_v2/models/loso/loso_{s}/seed{k}/ ("fold" column = held-out site).
rv2_train_salience.py itself is not edited.

    python scripts/rerun_v2/rv2_train_loso.py                  # all sites, seeds 0-5
    python scripts/rerun_v2/rv2_train_loso.py --sites ICMH --seeds 0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C            # noqa: E402
import rv2_loso as L              # noqa: E402
import rv2_train_salience as T    # noqa: E402

ROLE = "loso"
SEEDS = [0, 1, 2, 3, 4, 5]


def make_plan(man):
    def loso_fit_plan(role, site, j, cohort, outer, inner):
        S = L.loso_sets(site, cohort, man)
        C.assert_disjoint(S["pool"], S["test"], f"loso_{site}: train vs predict")
        return {"train": S["pool"], "pred": S["test"], "scope": f"loso_{site}", "gate": "loso",
                "sig_dir": L.LOSO_SIG_ROOT / f"loso_{site}"}
    return loso_fit_plan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default=",".join(L.SITES))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    a = ap.parse_args()
    sites = [s for s in a.sites.split(",") if s]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    if not set(sites) <= set(L.SITES) or not set(seeds) <= set(SEEDS):
        C.stop(f"addendum A3 pre-registers sites {L.SITES} and seeds {SEEDS} only")
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort)
    T.fit_plan = make_plan(L.load_splits())
    for site in sites:
        for seed in seeds:
            T.one_fit(ROLE, site, None, seed, cohort, outer, None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
