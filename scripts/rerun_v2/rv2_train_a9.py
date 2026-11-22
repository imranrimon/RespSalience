"""Addendum A9: linear training-group attribution (analysis_protocol_addendum_A9.yaml). Proxy fits on the strict inner folds.

Adapted from LinMix (Baniecki, Biecek & Pawelczyk, arXiv:2610.37390): for each inner fold, 56 RespSalience proxy fits are
trained on "vertex" mixes of seven training groups (site x age band), i.e. the per-epoch sampling share of each group is
set by a greedy fill of the capped simplex; rv2_addendum_a9.py then fits a linear surrogate from mix to inner-validation
outcome. Everything except the per-epoch composition is the frozen RespSalience recipe (rv2_train_salience: fit_plan,
load_signals, gate, network, target, optimiser, 70 epochs, final weights). At the natural mix (pi = prior) the code path
reproduces the frozen inner fit bit for bit, which the extra "natural_check" fit of every scope verifies.

    python scripts/rerun_v2/rv2_train_a9.py --outer 0        # 4 scopes x (1 natural check + 56 vertex mixes)
Each fit writes predictions.csv, a9_final.pt and DONE.json under models/a9/outer{k}_inner{j}/{natural_check|runNN}/;
an existing DONE fit is skipped, a partial one is moved to _failed_attempts/. Each scope's design is derived
deterministically and written once (design.csv, design_meta.json); a different existing design is a STOP.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np                 # noqa: E402
import pandas as pd                # noqa: E402
import rv2_common as C             # noqa: E402
import rv2_train_salience as T     # noqa: E402  (frozen: fit_plan, load_signals, require_gate, LR, WD, BATCH, EPOCHS, RS)

RS = T.RS
SEED = 20261120
KAPPA = 2.0                        # cap: no group above twice its natural share
M_RUNS = 56                        # 28 antithetic pairs per scope
N_CAND = 10_000                    # candidate designs; the best-conditioned is used
MIN_CELL = 10                      # cells with fewer infants in the full cohort merge into the next older band
BANDS = ("<2mo", "2-12mo", "12-60mo")
# the seven groups the merge rule gives on the frozen cohort (verified against the rule on every run)
GROUPS = (("G1", "CC", ("12-60mo",)), ("G2", "CC", ("2-12mo",)), ("G3", "ICMH", ("12-60mo",)),
          ("G4", "ICMH", ("2-12mo",)), ("G5", "ICMH", ("<2mo",)), ("G6", "UHC", ("12-60mo",)),
          ("G7", "UHC", ("<2mo", "2-12mo")))
GROUP_LABELS = {"G1": "CC 12-60 mo", "G2": "CC 2-12 mo", "G3": "ICMH 12-60 mo", "G4": "ICMH 2-12 mo",
                "G5": "ICMH <2 mo", "G6": "UHC 12-60 mo", "G7": "UHC <12 mo"}
EXTRA_COLS = ["a9_run", "a9_group"]


def derive_groups(cohort: pd.DataFrame):
    """Merge rule: per site, walk the bands young -> old; a cell with < MIN_CELL infants joins the next older band."""
    out = []
    for site in sorted(cohort["site"].unique()):
        pend = []
        for i, band in enumerate(BANDS):
            n = int(((cohort["site"] == site) & (cohort["age_band"] == band)).sum())
            if n == 0:
                continue
            pend.append(band)
            tot = int(((cohort["site"] == site) & cohort["age_band"].isin(pend)).sum())
            if tot >= MIN_CELL or i == len(BANDS) - 1:
                out.append((site, tuple(pend))); pend = []
    return out


def group_index(cohort: pd.DataFrame) -> pd.Series:
    """subject_id -> group index 0..6; STOP if the merge rule no longer gives the frozen seven groups."""
    got = sorted((s, tuple(sorted(b))) for s, b in derive_groups(cohort))
    want = sorted((s, tuple(sorted(b))) for _, s, b in GROUPS)
    if got != want:
        C.stop(f"A9: the group rule gives {got}, not the frozen groups {want}")
    g = pd.Series(-1, index=cohort["subject_id"].to_numpy(), dtype=int)
    for gi, (_, site, bands) in enumerate(GROUPS):
        m = ((cohort["site"] == site) & cohort["age_band"].isin(bands)).to_numpy()
        g.iloc[np.flatnonzero(m)] = gi
    if (g < 0).any():
        C.stop(f"A9: {int((g < 0).sum())} infants fall in no group")
    return g


def greedy_fill(u: np.ndarray, perm) -> np.ndarray:
    """LinMix vertex: fill groups to their caps in permutation order until the mix sums to 1."""
    pi = np.zeros(len(u)); rem = 1.0
    for g in perm:
        pi[g] = min(u[g], rem); rem = max(rem - pi[g], 0.0)
    return pi


def make_design(p: np.ndarray, k: int, j: int):
    """Best-conditioned of N_CAND antithetic designs (numpy default_rng([SEED, k, j]))."""
    u = np.minimum(1.0, KAPPA * p)
    rng = np.random.default_rng([SEED, int(k), int(j)])
    best, best_c = None, np.inf
    for _ in range(N_CAND):
        rows = []
        for _ in range(M_RUNS // 2):
            perm = rng.permutation(len(p))
            rows.append(greedy_fill(u, perm)); rows.append(greedy_fill(u, perm[::-1]))
        Pi = np.asarray(rows)
        c = float(np.linalg.cond(Pi))
        if c < best_c:
            best, best_c = Pi, c
    if np.abs(best.sum(1) - 1).max() > 1e-9 or (best > u[None, :] + 1e-12).any() or np.linalg.matrix_rank(best) < len(p):
        C.stop(f"A9 design outer{k}_inner{j}: invalid design")
    return best, best_c, u


def scope_design(plan: dict, gidx: pd.Series, k: int, j: int):
    gtr = gidx.loc[plan["train"]].to_numpy()
    sizes = np.bincount(gtr, minlength=len(GROUPS))
    if (sizes == 0).any():
        C.stop(f"A9 {plan['scope']}: a group has no training infant ({sizes.tolist()})")
    p = sizes / sizes.sum()
    Pi, cond, u = make_design(p, k, j)
    return {"p": p, "u": u, "Pi": Pi, "cond": cond, "sizes": sizes, "gtr": gtr}


def design_frame(scope: str, Pi: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(Pi, columns=[g for g, _, _ in GROUPS])
    df.insert(0, "run", [f"run{i:02d}" for i in range(len(Pi))]); df.insert(0, "scope", scope)
    return df


def write_or_verify_design(scope_dir: Path, scope: str, d: dict) -> str:
    """design.csv / design_meta.json written once; an existing different design is a STOP. Returns design.csv sha256."""
    f, fm = scope_dir / "design.csv", scope_dir / "design_meta.json"
    df = design_frame(scope, d["Pi"])
    if f.exists():
        old = pd.read_csv(f)
        if old.shape != df.shape or np.abs(old[df.columns[2:]].to_numpy() - d["Pi"]).max() > 1e-12:
            C.stop(f"A9 {scope}: design.csv on disk differs from the deterministic design")
    else:
        scope_dir.mkdir(parents=True, exist_ok=True)
        C.write_new_csv(f, df)
        C.write_new_json(fm, {"scope": scope, "groups": [g for g, _, _ in GROUPS], "prior": d["p"].tolist(),
                              "caps": d["u"].tolist(), "train_sizes": d["sizes"].tolist(), "kappa": KAPPA,
                              "m_runs": M_RUNS, "n_candidates": N_CAND, "seed": [SEED], "condition_number": d["cond"],
                              "written_utc": C.now_utc()})
    return C.sha256_file(f)


def allocate(pi: np.ndarray, n: int) -> np.ndarray:
    """Largest-remainder rounding of pi * n (ties to group order); sums to n."""
    x = np.round(pi * n, 9)
    base = np.floor(x).astype(int)
    r = int(n - base.sum())
    frac = x - base
    for g in sorted(range(len(pi)), key=lambda q: (-frac[q], q))[:r]:
        base[g] += 1
    return base


def one_fit(k, j, run, pi, d, design_sha, cohort, outer, inner, gidx):
    import torch
    import torch.nn as nn
    plan = T.fit_plan("inner", k, j, cohort, outer, inner)
    name = "natural_check" if run is None else f"run{run:02d}"
    out = C.OUT / "models" / "a9" / plan["scope"] / name
    if (out / "DONE.json").exists():
        print(f"[skip] A9 {plan['scope']} {name} (done)", flush=True)
        return
    if out.exists():
        dest = out.parent / "_failed_attempts" / f"{out.name}_{time.strftime('%Y%m%d-%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(out, dest)
    T.require_gate(plan["gate"], plan["scope"])
    t0 = time.time()
    Xtr, mtr = T.load_signals(plan["train"], plan["sig_dir"], plan["scope"], cohort)
    Xte, mte = T.load_signals(plan["pred"], plan["sig_dir"], plan["scope"], cohort)
    coh = cohort.set_index("subject_id")
    Ytr = np.stack([RS.gauss(float(coh.at[s, "gt_rr_bpm"])) for s in plan["train"]])
    n = len(plan["train"])
    members = [np.flatnonzero(d["gtr"] == g) for g in range(len(GROUPS))]
    n_alloc = allocate(pi, n)
    if (n_alloc > 2 * d["sizes"]).any() or int(n_alloc.sum()) != n:
        C.stop(f"A9 {plan['scope']} {name}: allocation {n_alloc.tolist()} breaks the caps")
    seed = 0 if run is None else int(run)
    grng = np.random.default_rng([SEED, int(k), int(j), 999 if run is None else int(run)])   # model RNG untouched
    dev = RS.DEV
    RS.set_seed(seed, deterministic=True)            # per fit, immediately before model construction (frozen)
    enc, head = RS.Encoder().to(dev), RS.SalHead().to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), T.LR, weight_decay=T.WD)
    lf = nn.BCELoss()
    Xtr_t, Ytr_t, Xte_t = (torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev), torch.tensor(Xte, device=dev))
    perm = np.arange(n)                              # persistent, shuffled in place each epoch as the frozen idx
    for ep in range(T.EPOCHS):
        parts = []
        for g in range(len(GROUPS)):
            q, r = divmod(int(n_alloc[g]), len(members[g]))
            if q:
                parts.append(np.repeat(members[g], q))
            if r:
                parts.append(grng.choice(members[g], r, replace=False))
        M = np.sort(np.concatenate(parts))           # natural mix: M == arange(n), so idx == the frozen idx
        enc.train(); head.train(); np.random.shuffle(perm)
        idx = M[perm]
        for i in range(0, len(idx), T.BATCH):
            b = idx[i:i + T.BATCH]; opt.zero_grad(); lf(head(enc(Xtr_t[b].unsqueeze(1))), Ytr_t[b]).backward(); opt.step()
    enc.eval(); head.eval()
    binsT = torch.tensor(RS.BINS, device=dev)
    with torch.no_grad():
        sal = head(enc(Xte_t.unsqueeze(1))); saln = sal / (sal.sum(1, keepdim=True) + 1e-8)
        pr = (saln * binsT).sum(1).cpu().numpy()
        thr = torch.tensor(coh.loc[plan["pred"], "threshold_bpm"].to_numpy(float), device=dev)
        pb = torch.stack([saln[q, binsT >= thr[q]].sum() for q in range(len(saln))]).cpu().numpy()
    if not (np.all(np.isfinite(pr)) and np.all(np.isfinite(pb))):
        C.stop(f"A9 {plan['scope']} {name}: non-finite predictions")
    out.mkdir(parents=True)
    ck = out / "a9_final.pt"
    torch.save({"model": "RespSalience-A9-proxy", "scope": plan["scope"], "run": name, "mix": pi.tolist(),
                "encoder_state_dict": {kk: v.cpu() for kk, v in enc.state_dict().items()},
                "head_state_dict": {kk: v.cpu() for kk, v in head.state_dict().items()},
                "settings": {"epochs": T.EPOCHS, "seed": seed, "train_ids_sha256": C.id_hash(plan["train"])}}, ck)
    ck_sha = C.sha256_file(ck)
    P = coh.loc[plan["pred"]].reset_index()
    gname = [GROUPS[g][0] for g in gidx.loc[plan["pred"]].to_numpy()]
    df = pd.DataFrame({
        "subject_id": P["subject_id"], "video_id": P["video_id"], "fold": k, "age_months": P["age_months"],
        "site": P["site"], "threshold_bpm": P["threshold_bpm"], "gt_rr_bpm": P["gt_rr_bpm"], "gt_tachy": P["gt_tachy"],
        "pred_rr_bpm": pr, "tachy_score": pb, "model_seed": seed, "extractor_fold": plan["scope"],
        "extractor_checkpoint_hash": mte["extractor_checkpoint_hash"].to_numpy(), "model_checkpoint_hash": ck_sha,
        "signal_path": mte["signal_path"].to_numpy(), "role": "a9_inner", "inner_fold": j,
        "age_band": P["age_band"], "sex": P["sex"], "model_train_ids_sha256": C.id_hash(plan["train"]),
        "n_train": n, "a9_run": name, "a9_group": gname})
    df = df[T.PRED_COLS + EXTRA_COLS]
    df.to_csv(out / "predictions.csv", index=False)
    C.write_new_json(out / "DONE.json", {"role": "a9_inner", "scope": plan["scope"], "run": name, "seed": seed,
                                          "mix": pi.tolist(), "n_alloc": n_alloc.tolist(), "design_sha256": design_sha,
                                          "n_train": n, "n_pred": len(plan["pred"]), "model_checkpoint_sha256": ck_sha,
                                          "predictions_sha256": C.sha256_file(out / "predictions.csv"),
                                          "seconds": round(time.time() - t0, 1), "finished_utc": C.now_utc(),
                                          "script_sha256": C.sha256_file(Path(__file__)),
                                          "git_head": C.git_info()["commit"], "torch": torch.__version__})
    print(f"[A9] {plan['scope']} {name}: n_train={n} alloc={n_alloc.tolist()} {time.time() - t0:.1f}s", flush=True)
    del enc, head, Xtr_t, Ytr_t, Xte_t
    if dev == "cuda":
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", default="0,1,2,3,4")
    ap.add_argument("--inner", default="0,1,2,3")
    a = ap.parse_args()
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort); inner = C.load_inner_folds()
    gidx = group_index(cohort)
    for k in [int(x) for x in a.outer.split(",")]:
        for j in [int(x) for x in a.inner.split(",")]:
            plan = T.fit_plan("inner", k, j, cohort, outer, inner)
            d = scope_design(plan, gidx, k, j)
            dsha = write_or_verify_design(C.OUT / "models" / "a9" / plan["scope"], plan["scope"], d)
            one_fit(k, j, None, d["p"], d, dsha, cohort, outer, inner, gidx)          # natural mix = frozen fit, seed 0
            for run in range(M_RUNS):
                one_fit(k, j, run, d["Pi"][run], d, dsha, cohort, outer, inner, gidx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
