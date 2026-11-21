"""Addendum A3: train ONE site-held-out EfficientPhys extractor (leave-one-site-out).

Runs the frozen rv2_extractor.main() unchanged, with only its scope resolver swapped for the leave-one-site-out
resolver (rv2_loso.loso_sets): optimisation = extr_opt, monitoring = extr_mon (final-epoch weights, so monitoring
never selects weights), extraction = all 332 children, signals -> data/pedrr_signals_learned_loso/loso_{site}/.
Everything else -- frozen-config drift check, cache preflight, exact loaded-ID assertions, final-epoch verification,
strict extraction and provenance -- is the frozen code path. rv2_extractor.py itself is not edited.

    python scripts/rerun_v2/rv2_extractor_loso.py --site ICMH [--dry-run]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rv2_common as C      # noqa: E402
import rv2_loso as L        # noqa: E402


def resolve_loso(site: str) -> dict:
    cohort = C.load_cohort()
    S = L.loso_sets(site, cohort, L.load_splits())
    scope = f"loso_{site}"
    C.assert_disjoint(S["test"], S["opt"] + S["mon"], f"{scope}: held-out site children in extractor training")
    return {"scope": scope, "outer": None, "inner": None, "cohort": cohort, "opt": S["opt"], "mon": S["mon"],
            "extract": S["extract"], "roles": S["roles"], "sig_dir": L.LOSO_SIG_ROOT / scope,
            "run_dir": C.EXTRACTOR_ROOT / scope, "name": f"rv2_effphys_{scope}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", choices=L.SITES, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-free-ram-gb", type=float, default=3.0)
    a = ap.parse_args()
    import rv2_extractor as X
    X.resolve = lambda outer_k, inner_j, smoke_root=None: resolve_loso(a.site)
    sys.argv = [X.__file__, "--outer", "0", "--min-free-ram-gb", str(a.min_free_ram_gb)] + (["--dry-run"] if a.dry_run else [])
    rc = X.main()
    if rc == 0 and not a.dry_run:
        side = C.EXTRACTOR_ROOT / f"loso_{a.site}" / "loso_wrapper.json"
        if not side.exists():
            C.write_new_json(side, {"site": a.site, "wrapper_sha256": C.sha256_file(Path(__file__)),
                                    "loso_split_freeze_sha256": C.sha256_file(L.FREEZE),
                                    "loso_split_manifest_sha256": C.sha256_file(L.MANIFEST),
                                    "note": "rv2_extractor.main() run with the leave-one-site-out resolver (addendum A3)"})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
