"""Addendum A10: leave-one-group-out contributions at the natural training mix (analysis_protocol_addendum_A10.yaml).

A direct, surrogate-free measurement of A9's headline quantity c_g = f(p) - f(p^(-g)) on the 20 strict inner folds.
For every inner fold: K_SEEDS RespSalience fits at the natural mix p and K_SEEDS fits at each of the seven
leave-one-group-out mixes p^(-g): group g receives no example and its per-epoch slots go to the other six groups in
proportion to their natural shares, so every epoch keeps the frozen number of examples (and gradient steps). The
per-epoch composition code is A9's (rv2_train_a9: frozen groups, largest-remainder allocation, repeat-then-draw), which
at the natural mix reproduces the frozen inner fit bit for bit (all 20 A9 natural checks: difference 0). The eight
conditions of a fold share the model seeds 0..K_SEEDS-1 (common random numbers: same initial weights, same shuffle
stream); only the draws that fill the reallocated slots use their own generator.

    python scripts/rerun_v2/rv2_train_a10.py --outer 0      # 4 scopes x 8 conditions x K_SEEDS seeds
Each fit writes predictions.csv, a10_final.pt and DONE.json under
models/a10/outer{k}_inner{j}/{natural|minus_G1..minus_G7}/seed{s}/; an existing DONE fit is skipped and a partial one is
moved to _failed_attempts/. Nothing here reads an outer-test child (fit_plan asserts it).
"""
from __future__ import annotations

import argparse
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
import rv2_train_a9 as A9          # noqa: E402  (frozen A9 groups, group_index, allocate)

RS = T.RS
SEED = 20261123                    # generator of the draws that fill reallocated slots (model seeds are 0..K_SEEDS-1)
K_SEEDS = 9                        # fixed by the pre-registered power rule (rv2_addendum_a10.py power)
GROUPS = [g for g, _, _ in A9.GROUPS]
CONDITIONS = ["natural"] + [f"minus_{g}" for g in GROUPS]     # condition index 0 = natural, i = without group G_i
EXTRA_COLS = ["a10_condition", "a10_group"]


def scope_prior(plan: dict, gidx: pd.Series) -> dict:
    gtr = gidx.loc[plan["train"]].to_numpy()
    sizes = np.bincount(gtr, minlength=len(GROUPS))
    if (sizes == 0).any():
        C.stop(f"A10 {plan['scope']}: a group has no training infant ({sizes.tolist()})")
    return {"p": sizes / sizes.sum(), "sizes": sizes, "gtr": gtr}


def condition_mix(p: np.ndarray, ci: int) -> np.ndarray:
    """Condition 0: the natural mix p; condition i (1..7): p without group G_i, renormalised (A9's p^(-g))."""
    if ci == 0:
        return p.copy()
    g = ci - 1
    if p[g] >= 0.5:
        C.stop(f"A10: group {GROUPS[g]} holds {p[g]:.3f} of the training infants (>= 0.5: outside the capped simplex)")
    q = p / (1 - p[g]); q[g] = 0.0
    return q


def one_fit(k, j, ci, seed, d, cohort, outer, inner, gidx):
    import torch
    import torch.nn as nn
    plan = T.fit_plan("inner", k, j, cohort, outer, inner)
    cond = CONDITIONS[ci]
    out = C.OUT / "models" / "a10" / plan["scope"] / cond / f"seed{seed}"
    if (out / "DONE.json").exists():
        print(f"[skip] A10 {plan['scope']} {cond} seed{seed} (done)", flush=True)
        return
    if out.exists():
        dest = out.parent / "_failed_attempts" / f"{out.name}_{time.strftime('%Y%m%d-%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(out, dest)
    T.require_gate(plan["gate"], plan["scope"])
    t0 = time.time()
    pi = condition_mix(d["p"], ci)
    Xtr, mtr = T.load_signals(plan["train"], plan["sig_dir"], plan["scope"], cohort)
    Xte, mte = T.load_signals(plan["pred"], plan["sig_dir"], plan["scope"], cohort)
    coh = cohort.set_index("subject_id")
    Ytr = np.stack([RS.gauss(float(coh.at[s, "gt_rr_bpm"])) for s in plan["train"]])
    n = len(plan["train"])
    members = [np.flatnonzero(d["gtr"] == g) for g in range(len(GROUPS))]
    n_alloc = A9.allocate(pi, n)
    if (n_alloc > 2 * d["sizes"]).any() or int(n_alloc.sum()) != n or (ci > 0 and n_alloc[ci - 1] != 0):
        C.stop(f"A10 {plan['scope']} {cond}: allocation {n_alloc.tolist()} breaks the caps or keeps the left-out group")
    if ci == 0 and not np.array_equal(n_alloc, d["sizes"]):
        C.stop(f"A10 {plan['scope']}: the natural allocation {n_alloc.tolist()} is not the group sizes {d['sizes'].tolist()}")
    grng = np.random.default_rng([SEED, int(k), int(j), int(ci), int(seed)])   # model RNG untouched
    dev = RS.DEV
    RS.set_seed(seed, deterministic=True)            # per fit, immediately before model construction (frozen)
    enc, head = RS.Encoder().to(dev), RS.SalHead().to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), T.LR, weight_decay=T.WD)
    lf = nn.BCELoss()
    Xtr_t, Ytr_t, Xte_t = (torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev), torch.tensor(Xte, device=dev))
    perm = np.arange(n)                              # persistent, shuffled in place each epoch as the frozen idx
    for ep in range(T.EPOCHS):
        parts = []
        for g in range(len(GROUPS)):                 # a left-out group has n_alloc 0: nothing appended, no draw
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
        C.stop(f"A10 {plan['scope']} {cond} seed{seed}: non-finite predictions")
    out.mkdir(parents=True)
    ck = out / "a10_final.pt"
    torch.save({"model": "RespSalience-A10-logo", "scope": plan["scope"], "condition": cond, "mix": pi.tolist(),
                "encoder_state_dict": {kk: v.cpu() for kk, v in enc.state_dict().items()},
                "head_state_dict": {kk: v.cpu() for kk, v in head.state_dict().items()},
                "settings": {"epochs": T.EPOCHS, "seed": seed, "train_ids_sha256": C.id_hash(plan["train"])}}, ck)
    ck_sha = C.sha256_file(ck)
    P = coh.loc[plan["pred"]].reset_index()
    gname = [GROUPS[g] for g in gidx.loc[plan["pred"]].to_numpy()]
    df = pd.DataFrame({
        "subject_id": P["subject_id"], "video_id": P["video_id"], "fold": k, "age_months": P["age_months"],
        "site": P["site"], "threshold_bpm": P["threshold_bpm"], "gt_rr_bpm": P["gt_rr_bpm"], "gt_tachy": P["gt_tachy"],
        "pred_rr_bpm": pr, "tachy_score": pb, "model_seed": seed, "extractor_fold": plan["scope"],
        "extractor_checkpoint_hash": mte["extractor_checkpoint_hash"].to_numpy(), "model_checkpoint_hash": ck_sha,
        "signal_path": mte["signal_path"].to_numpy(), "role": "a10_inner", "inner_fold": j,
        "age_band": P["age_band"], "sex": P["sex"], "model_train_ids_sha256": C.id_hash(plan["train"]),
        "n_train": n, "a10_condition": cond, "a10_group": gname})
    df = df[T.PRED_COLS + EXTRA_COLS]
    df.to_csv(out / "predictions.csv", index=False)
    C.write_new_json(out / "DONE.json", {"role": "a10_inner", "scope": plan["scope"], "condition": cond, "seed": seed,
                                          "mix": pi.tolist(), "n_alloc": n_alloc.tolist(), "group_sizes": d["sizes"].tolist(),
                                          "n_train": n, "n_pred": len(plan["pred"]), "model_checkpoint_sha256": ck_sha,
                                          "predictions_sha256": C.sha256_file(out / "predictions.csv"),
                                          "seconds": round(time.time() - t0, 1), "finished_utc": C.now_utc(),
                                          "script_sha256": C.sha256_file(Path(__file__)),
                                          "git_head": C.git_info()["commit"], "torch": torch.__version__})
    print(f"[A10] {plan['scope']} {cond} seed{seed}: n_train={n} alloc={n_alloc.tolist()} {time.time() - t0:.1f}s", flush=True)
    del enc, head, Xtr_t, Ytr_t, Xte_t
    if dev == "cuda":
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", default="0,1,2,3,4")
    ap.add_argument("--inner", default="0,1,2,3")
    a = ap.parse_args()
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort); inner = C.load_inner_folds()
    gidx = A9.group_index(cohort)
    for k in [int(x) for x in a.outer.split(",")]:
        for j in [int(x) for x in a.inner.split(",")]:
            plan = T.fit_plan("inner", k, j, cohort, outer, inner)
            d = scope_prior(plan, gidx)
            for seed in range(K_SEEDS):
                for ci in range(len(CONDITIONS)):
                    one_fit(k, j, ci, seed, d, cohort, outer, inner, gidx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
