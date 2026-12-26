"""Addendum A22 (analysis_protocol_addendum_A22.yaml, deviation D36) -- POST HOC: RespSalience given PRISM-Breath's
inputs. The registered RespSalience reads the learned flow only; PRISM-Breath reads the learned flow and the band-passed
mean-intensity signal (stored as 'depth' in every signal file; audio is all zeros and is not used by either model).

Roles (each the registered primary role with one change; 5 outer folds x seeds 0-5):
  a22_flowint   two input channels, flow and intensity: RS.prep on each (the 1,400-sample intensity is zero-padded to
                1,440 at the end by RS.prep itself); the first convolution takes 2 channels instead of 1
  a22_int       the intensity channel alone (descriptive)
Family A22 (paired DeLong, BH over two): H22a flow+intensity mass vs the registered flow-only mass;
                                         H22b flow+intensity mass vs its own mean margin.
Single pre-specified test H22c, run only after addendum A20's analysis exists: flow+intensity mass vs A20's six-seed
PRISM-Breath on the 57.6-s signal and outer-training children (inputs, window, children and seeds then all matched).

    python scripts/rerun_v2/rv2_addendum_a22.py check --out <scratch dir>
    python scripts/rerun_v2/rv2_addendum_a22.py fit
    python scripts/rerun_v2/rv2_addendum_a22.py analyze          # H22a, H22b, descriptive
    python scripts/rerun_v2/rv2_addendum_a22.py analyze_prism    # H22c (needs addendum_A20/prism_full6_ensemble.csv)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import numpy as np                          # noqa: E402
import pandas as pd                         # noqa: E402
import rv2_common as C                      # noqa: E402
import rv2_train_salience as T              # noqa: E402  (fit_plan, EPOCHS, BATCH, LR, WD, PRED_COLS)
import rv2_addendum_a18 as A18              # noqa: E402  (rd, auroc, bh, cohort_aligned, seeds_aligned, boot_ci)
import rv2_addendum_a21 as A21              # noqa: E402  (load_role, ens, hyp_table, metric_rows, seed_rows)
from rv2_signal_gate import require_gate    # noqa: E402
import train_resp_salience_ssl as RS        # noqa: E402  (prep, gauss, SalHead, set_seed, BINS, N, DEV)
from compare_clinical_models import delong_test  # noqa: E402

ADDENDUM = HERE / "analysis_protocol_addendum_A22.yaml"
SEED = 20261125
SEEDS = (0, 1, 2, 3, 4, 5)
TOL_REPRO, TOL_REG = 1e-6, 1e-12
INT_LEN = 1400
MIN_FREE_RAM_START = 2.0                       # measured after torch and the analysis modules are loaded
ROLES = {"a22_flowint": ("flow", "depth"), "a22_int": ("depth",)}
A20_ENS = C.OUT / "addendum_A20" / "prism_full6_ensemble.csv"
A20_CHECKS = C.OUT / "addendum_A20" / "analysis_checks.json"
REGISTERED_AUROC = {"E": 0.9608294930875576, "R1": 0.9136424731182796, "P6": 0.8872407834101381}
P6_FILE = C.OUT / "addendum_A1" / "predictions" / "prism6_ensemble.csv"


def adir(out: Path) -> Path:
    return out / "addendum_A22"


def record_protocol(out: Path) -> str:
    d = adir(out); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A22.yaml differs from the copy used for earlier A22 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def make_encoder(in_ch: int):
    """RS.Encoder with the first convolution's input channels as an argument (identical modules and creation order)."""
    import torch.nn as nn

    class Encoder(nn.Module):
        def __init__(s):
            super().__init__()
            def blk(ci, co, k): return nn.Sequential(nn.Conv1d(ci, co, k, padding=k // 2), nn.BatchNorm1d(co), nn.ReLU(), nn.MaxPool1d(2))
            s.net = nn.Sequential(blk(in_ch, 32, 65), blk(32, 64, 33), blk(64, 128, 17), nn.Conv1d(128, 128, 9, padding=4),
                                  nn.BatchNorm1d(128), nn.ReLU())

        def forward(s, x): return s.net(x)
    return Encoder()


def load_inputs(ids, sig_dir, scope, cohort, channels):
    """T.load_signals' checks plus the intensity channel's: 1,400 finite samples. Returns (n, len(channels), 1440)."""
    coh = cohort.set_index("subject_id"); X, meta = [], []
    for s in ids:
        f = sig_dir / C.signal_name(s, coh.at[s, "video_id"])
        if not f.is_file():
            C.stop(f"{scope}: signal file missing for {s} ({f})")
        z = np.load(f, allow_pickle=False)
        fl = np.asarray(z["flow"], dtype=float); dp = np.asarray(z["depth"], dtype=float)
        if fl.shape != (C.SIGNAL_LEN,) or not np.all(np.isfinite(fl)):
            C.stop(f"{scope}: invalid flow for {s}")
        if dp.shape != (INT_LEN,) or not np.all(np.isfinite(dp)):
            C.stop(f"{scope}: invalid intensity for {s} (shape {dp.shape})")
        if str(z["rv2_extractor_id"]) != scope:
            C.stop(f"{s}: signal from extractor {z['rv2_extractor_id']} used for {scope}")
        if abs(float(z["gt"]) - float(coh.at[s, "gt_rr_bpm"])) > 1e-6:
            C.stop(f"{s}: signal gt disagrees with cohort")
        ch = {"flow": RS.prep(fl), "depth": RS.prep(dp)}
        x = np.stack([ch[c] for c in channels])
        if x.shape != (len(channels), RS.N) or not np.all(np.isfinite(x)):
            C.stop(f"{s}: invalid preprocessed input")
        X.append(x)
        meta.append({"subject_id": s, "signal_path": str(f.relative_to(C.ROOT)),
                     "extractor_checkpoint_hash": str(z["rv2_extractor_ckpt_sha256"])})
    return np.stack(X).astype(np.float32), pd.DataFrame(meta)


def fit_predict(Xtr, Ytr, Xte, thr, seed, in_ch, epochs=T.EPOCHS):
    """The primary role's fit (rv2_train_salience.one_fit), statement for statement, on (n, channels, 1440) inputs."""
    import torch
    import torch.nn as nn
    dev = RS.DEV
    RS.set_seed(seed, deterministic=True)
    enc, head = make_encoder(in_ch).to(dev), RS.SalHead().to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), T.LR, weight_decay=T.WD)
    lf = nn.BCELoss()
    Xtr_t, Ytr_t, Xte_t = (torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev), torch.tensor(Xte, device=dev))
    idx = np.arange(len(Xtr_t))
    for ep in range(epochs):
        enc.train(); head.train(); np.random.shuffle(idx)
        for i in range(0, len(idx), T.BATCH):
            b = idx[i:i + T.BATCH]; opt.zero_grad(); lf(head(enc(Xtr_t[b])), Ytr_t[b]).backward(); opt.step()
    enc.eval(); head.eval()
    binsT = torch.tensor(RS.BINS, device=dev)
    with torch.no_grad():
        sal = head(enc(Xte_t)); saln = sal / (sal.sum(1, keepdim=True) + 1e-8)
        pr = (saln * binsT).sum(1).cpu().numpy()
        thr_t = torch.tensor(np.asarray(thr, float), device=dev)
        pb = torch.stack([saln[q, binsT >= thr_t[q]].sum() for q in range(len(saln))]).cpu().numpy()
        saln_np = saln.cpu().numpy().astype(np.float32)
    state = ({kk: v.cpu() for kk, v in enc.state_dict().items()}, {kk: v.cpu() for kk, v in head.state_dict().items()})
    del enc, head, Xtr_t, Ytr_t, Xte_t
    if dev == "cuda":
        torch.cuda.empty_cache()
    return pr, pb, saln_np, state


def fold_data(k, cohort, outer, channels):
    plan = T.fit_plan("primary", k, None, cohort, outer, None)
    require_gate(plan["gate"], plan["scope"])
    Xtr, _ = load_inputs(plan["train"], plan["sig_dir"], plan["scope"], cohort, channels)
    Xte, mte = load_inputs(plan["pred"], plan["sig_dir"], plan["scope"], cohort, channels)
    coh = cohort.set_index("subject_id")
    Ytr = np.stack([RS.gauss(float(coh.at[s, "gt_rr_bpm"])) for s in plan["train"]])
    thr = coh.loc[plan["pred"], "threshold_bpm"].to_numpy(float)
    return plan, Xtr, Ytr, Xte, mte, thr


def run_fits(out: Path, cohort, outer, log, roles, smoke=False):
    import torch
    coh = cohort.set_index("subject_id")
    for role in roles:
        chans = ROLES[role]
        for k in ([0] if smoke else range(C.N_FOLDS)):
            cache = None
            for seed in ([0] if smoke else SEEDS):
                od = out / "models" / role / f"outer{k}" / f"seed{seed}"
                if (od / "DONE.json").exists():
                    log(f"[skip] {role} outer{k} seed{seed} (done)"); continue
                if od.exists():
                    dest = od.parent / "_failed_attempts" / f"{od.name}_{time.strftime('%Y%m%d-%H%M%S')}"
                    dest.parent.mkdir(parents=True, exist_ok=True); os.replace(od, dest)
                if cache is None:
                    cache = fold_data(k, cohort, outer, chans)
                plan, Xtr, Ytr, Xte, mte, thr = cache
                t0 = time.time()
                pr, pb, saln, (esd, hsd) = fit_predict(Xtr, Ytr, Xte, thr, seed, len(chans), epochs=1 if smoke else T.EPOCHS)
                if not (np.all(np.isfinite(pr)) and np.all(np.isfinite(pb))):
                    C.stop(f"A22 {role} outer{k} seed{seed}: non-finite predictions")
                od.mkdir(parents=True)
                ck = od / f"{role}_final.pt"
                torch.save({"format_version": RS.CKPT_FORMAT, "model": f"RespSalience, inputs {'+'.join(chans)} (addendum A22)",
                            "encoder_state_dict": esd, "head_state_dict": hsd,
                            "config": {"channels": list(chans), "in_channels": len(chans), "bins_bpm": RS.BINS.tolist(),
                                       "fs_hz": RS.FS, "window_samples": RS.N, "intensity_samples": INT_LEN,
                                       "intensity_padding": "RS.prep zero-pads 1400 -> 1440 at the end",
                                       "bandpass_hz": [0.1, 1.7], "epochs": 1 if smoke else T.EPOCHS, "seed": seed,
                                       "role": role, "scope": plan["scope"], "outer_fold": k,
                                       "train_ids_sha256": C.id_hash(plan["train"]), "n_train_signals": len(plan["train"]),
                                       "signal_dir": str(plan["sig_dir"].relative_to(C.ROOT)), "weights": "final_epoch"}}, ck)
                ck_sha = C.sha256_file(ck)
                P = coh.loc[plan["pred"]].reset_index()
                df = pd.DataFrame({
                    "subject_id": P["subject_id"], "video_id": P["video_id"], "fold": k, "age_months": P["age_months"],
                    "site": P["site"], "threshold_bpm": P["threshold_bpm"], "gt_rr_bpm": P["gt_rr_bpm"],
                    "gt_tachy": P["gt_tachy"], "pred_rr_bpm": pr, "tachy_score": pb, "model_seed": seed,
                    "extractor_fold": plan["scope"], "extractor_checkpoint_hash": mte["extractor_checkpoint_hash"].to_numpy(),
                    "model_checkpoint_hash": ck_sha, "signal_path": mte["signal_path"].to_numpy(), "role": role,
                    "inner_fold": "", "age_band": P["age_band"], "sex": P["sex"],
                    "model_train_ids_sha256": C.id_hash(plan["train"]), "n_train": len(plan["train"])})[T.PRED_COLS]
                df.to_csv(od / "predictions.csv", index=False)
                np.savez_compressed(od / "salience_distributions.npz", subject_id=np.array(plan["pred"]),
                                    bins_bpm=RS.BINS, saln=saln)
                C.write_new_json(od / "DONE.json", {"role": role, "channels": list(chans), "scope": plan["scope"],
                                                    "seed": seed, "n_train": len(plan["train"]), "n_pred": len(plan["pred"]),
                                                    "model_checkpoint_sha256": ck_sha,
                                                    "predictions_sha256": C.sha256_file(od / "predictions.csv"),
                                                    "seconds": round(time.time() - t0, 1), "finished_utc": C.now_utc(),
                                                    "script_sha256": C.sha256_file(Path(__file__)),
                                                    "addendum_sha256": C.sha256_file(ADDENDUM),
                                                    "git_head": C.git_info()["commit"], "torch": torch.__version__,
                                                    "smoke": smoke})
                log(f"[{role}] outer{k} seed{seed}: n_train={len(plan['train'])} n_pred={len(plan['pred'])} {time.time() - t0:.1f}s")


def gates(cohort, outer, log) -> dict:
    g = {}
    coh = cohort.set_index("subject_id")
    # G1: the A22 path with one flow channel reproduces registered primary outer0/seed0
    plan, Xtr, Ytr, Xte, _, thr = fold_data(0, cohort, outer, ("flow",))
    pr, pb, _, _ = fit_predict(Xtr, Ytr, Xte, thr, 0, 1)
    reg = A18.rd(C.OUT / "models" / "primary" / "outer0" / "seed0" / "predictions.csv")
    if list(reg.subject_id) != plan["pred"]:
        C.stop("A22 G1: registered outer0/seed0 predictions are not in plan order")
    g["G1_max_abs_rate_diff"] = float(np.max(np.abs(pr - reg.pred_rr_bpm.to_numpy(float))))
    g["G1_max_abs_score_diff"] = float(np.max(np.abs(pb - reg.tachy_score.to_numpy(float))))
    log(f"[A22 G1] one-channel A22 path vs registered primary outer0/seed0: rate {g['G1_max_abs_rate_diff']:.2e}, "
        f"score {g['G1_max_abs_score_diff']:.2e}")
    if max(g["G1_max_abs_rate_diff"], g["G1_max_abs_score_diff"]) > TOL_REPRO:
        C.stop("A22 G1: the A22 training path does not reproduce the registered primary fit")
    # G2: children equal to all six registered primary fits per fold
    for k in range(C.N_FOLDS):
        pk = T.fit_plan("primary", k, None, cohort, outer, None); h = C.id_hash(pk["train"])
        for s in SEEDS:
            d = A18.rd(C.OUT / "models" / "primary" / f"outer{k}" / f"seed{s}" / "predictions.csv")
            if set(d.model_train_ids_sha256.astype(str)) != {h} or list(d.subject_id) != pk["pred"]:
                C.stop(f"A22 G2: outer{k} primary seed{s} trained or predicted on different children")
    log("[A22 G2] training and test children equal all six registered primary fits in every fold")
    # G3: the intensity signal is a fixed per-child input: identical in every fold directory that holds the child
    seen, n_files = {}, 0
    for k in range(C.N_FOLDS):
        pk = T.fit_plan("primary", k, None, cohort, outer, None)
        for s in pk["train"] + pk["pred"]:
            z = np.load(pk["sig_dir"] / C.signal_name(s, coh.at[s, "video_id"]), allow_pickle=False)
            dp = np.asarray(z["depth"], dtype=np.float32); n_files += 1
            if dp.shape != (INT_LEN,) or not np.all(np.isfinite(dp)):
                C.stop(f"A22 G3: invalid intensity for {s} in fold {k}")
            if s in seen and not np.array_equal(seen[s], dp):
                C.stop(f"A22 G3: intensity for {s} differs between fold directories")
            seen[s] = dp
    if len(seen) != 332:
        C.stop(f"A22 G3: intensity found for {len(seen)} children, expected 332")
    g["G3_intensity_files"] = n_files; g["G3_children"] = len(seen)
    log(f"[A22 G3] intensity: {n_files} files, 332 children, identical across fold directories, 1,400 finite samples each")
    # G4: registered AUROCs
    y = coh.gt_tachy.to_numpy(int); thrc = coh.threshold_bpm.to_numpy(float)
    E = A18.cohort_aligned(A18.rd(A21.FILES["E"]), coh, "primary_ensemble")
    P6 = A18.cohort_aligned(A18.rd(P6_FILE), coh, "prism6_ensemble")
    got = {"E": A18.auroc(y, E.tachy_score), "R1": A18.auroc(y, E.pred_rr_bpm.to_numpy(float) - thrc),
           "P6": A18.auroc(y, P6.tachy_score)}
    for kk, v in got.items():
        if abs(v - REGISTERED_AUROC[kk]) > TOL_REG:
            C.stop(f"A22 G4: registered AUROC {kk} {v!r} != {REGISTERED_AUROC[kk]!r}")
    g["G4_registered_aurocs"] = got
    log("[A22 G4] registered AUROCs reproduced to 1e-12: " + ", ".join(f"{k} {v:.6f}" for k, v in got.items()))
    return g


def analyze(out: Path, cohort, outer, log) -> dict:
    od = adir(out); coh = cohort.set_index("subject_id")
    y = coh.gt_tachy.to_numpy(int); thr = coh.threshold_bpm.to_numpy(float); gt = coh.gt_rr_bpm.to_numpy(float)
    band = coh.age_band.to_numpy(str)
    E = A18.cohort_aligned(A18.rd(A21.FILES["E"]), coh, "primary_ensemble")
    L = {r: A21.load_role(out, r, coh, cohort, outer) for r in ROLES}
    rate = {r: A21.ens(L[r], "pred_rr_bpm") for r in ROLES}; mass = {r: A21.ens(L[r], "tachy_score") for r in ROLES}
    sc = {"R2": E.tachy_score.to_numpy(float), "R1": E.pred_rr_bpm.to_numpy(float) - thr,
          "FI_mass": mass["a22_flowint"], "FI_mean": rate["a22_flowint"] - thr,
          "I_mass": mass["a22_int"], "I_mean": rate["a22_int"] - thr}
    H = [("H22a", "FI_mass", "R2", "flow+intensity threshold mass vs registered flow-only threshold mass"),
         ("H22b", "FI_mass", "FI_mean", "flow+intensity: threshold mass vs mean margin, same weights")]
    Ht, ci = A21.hyp_table(y, sc, H, np.random.default_rng([SEED, 22, 1]))
    ci2 = A18.boot_ci(y, {"I_mass": sc["I_mass"], "I_mean": sc["I_mean"], "R2": sc["R2"]}, [("I_mass", "R2")],
                      np.random.default_rng([SEED, 22, 2]), A21.N_BOOT)
    ci.update({k: ci2[k] for k in ("I_mass", "I_mean", "I_mass-R2")})   # R2's interval stays the one from the H22 bootstrap
    m = A21.metric_rows(y, thr, gt, band, {
        "R2": ("RespSalience flow only (registered), threshold mass", sc["R2"], E.pred_rr_bpm.to_numpy(float)),
        "R1": ("RespSalience flow only (registered), mean margin", sc["R1"], None),
        "FI_mass": ("RespSalience flow + intensity, threshold mass", sc["FI_mass"], rate["a22_flowint"]),
        "FI_mean": ("RespSalience flow + intensity, mean margin", sc["FI_mean"], None),
        "I_mass": ("RespSalience intensity only, threshold mass", sc["I_mass"], rate["a22_int"]),
        "I_mean": ("RespSalience intensity only, mean margin", sc["I_mean"], None)}, ci)
    lo, hi, nb = ci["I_mass-R2"]
    extra = pd.DataFrame([{"contrast": "I_mass - R2 (descriptive)", "delta": A18.auroc(y, sc["I_mass"]) - A18.auroc(y, sc["R2"]),
                           "delta_ci_low": lo, "delta_ci_high": hi, "n_boot_used": nb}])
    seeds = A21.seed_rows(y, gt, thr, L["a22_flowint"], "FI_mass", "tachy_score") + \
        A21.seed_rows(y, gt, thr, L["a22_int"], "I_mass", "tachy_score")
    od.mkdir(parents=True, exist_ok=True)
    for name, df in (("hypotheses.csv", Ht), ("metrics.csv", m), ("descriptive_contrasts.csv", extra),
                     ("seed_metrics.csv", pd.DataFrame(seeds))):
        C.write_new_csv(od / name, df)
    ens = coh[["video_id", "age_months", "age_band", "threshold_bpm", "gt_rr_bpm", "gt_tachy"]].copy()
    ens["fold"] = E.fold.to_numpy(int)
    for r in ROLES:
        ens[f"{r}_pred_rr_bpm"] = rate[r]; ens[f"{r}_tachy_score"] = mass[r]
    C.write_new_csv(od / "a22_ensembles.csv", ens.reset_index())
    return {}


def analyze_prism(out: Path, cohort, log) -> None:
    od = adir(out); coh = cohort.set_index("subject_id")
    if not (A20_ENS.is_file() and A20_CHECKS.is_file()):
        C.stop("A22 H22c: addendum A20's analysis outputs do not exist yet")
    ens = A18.rd(od / "a22_ensembles.csv").set_index("subject_id").loc[coh.index]
    PF6 = A18.cohort_aligned(A18.rd(A20_ENS), coh, "A20 prism_full6_ensemble")
    y = coh.gt_tachy.to_numpy(int)
    sc = {"FI_mass": ens["a22_flowint_tachy_score"].to_numpy(float), "PF6": PF6.tachy_score.to_numpy(float)}
    aa, ab, p = delong_test(y, sc["FI_mass"], sc["PF6"])
    lo, hi, nb = A18.boot_ci(y, sc, [("FI_mass", "PF6")], np.random.default_rng([SEED, 22, 3]), A21.N_BOOT)["FI_mass-PF6"]
    row = {"hypothesis": "H22c", "contrast": "RespSalience flow+intensity six-seed vs PRISM-Breath 57.6-s six-seed (A20); "
                                             "inputs, window, training children and seeds matched",
           "auroc_a": aa, "auroc_b": ab, "delta": aa - ab, "delta_ci_low": lo, "delta_ci_high": hi, "n_boot_used": nb,
           "paired_delong_p": p, "significant_p_lt_0.05": bool(p < 0.05), "a20_analysis_checks_sha256": C.sha256_file(A20_CHECKS)}
    C.write_new_csv(od / "h22c.csv", pd.DataFrame([row]))
    log(f"[A22 H22c] written ({od / 'h22c.csv'})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("check", "fit", "analyze", "analyze_prism"))
    ap.add_argument("--out", default=str(C.OUT))
    a = ap.parse_args()
    out = Path(a.out).resolve(); real = out == C.OUT.resolve()
    if a.part == "check" and real:
        C.stop("check writes to a scratch directory only (pass --out)")
    if a.part != "check" and not real:
        C.stop("fit and analyze write the registered outputs only")
    sha = record_protocol(out); logf = adir(out) / "a22.log"

    def log(s):
        print(s, flush=True)
        with open(logf, "a", encoding="utf-8") as fh:
            fh.write(f"{C.now_utc()} {s}\n")
    t0 = time.time()
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort)
    log(f"[A22] {a.part} start; addendum sha256 {sha}; git {C.git_info()['commit']}")
    if a.part in ("check", "fit"):
        if C.free_ram_gb() < MIN_FREE_RAM_START:
            C.stop(f"A22: only {C.free_ram_gb():.1f} GB host RAM free (need {MIN_FREE_RAM_START})")
        g = gates(cohort, outer, log)
        g.update({"addendum_sha256": sha, "script_sha256": C.sha256_file(Path(__file__)), "git": C.git_info()["commit"],
                  "finished_utc": C.now_utc()})
        C.write_new_json(adir(out) / f"gates_{time.strftime('%Y%m%d-%H%M%S')}.json", g)
    if a.part == "check":
        run_fits(out, cohort, outer, log, list(ROLES), smoke=True)
        for role in ROLES:
            d = A18.rd(out / "models" / role / "outer0" / "seed0" / "predictions.csv")
            log(f"[A22 check] smoke {role}: {len(d)} rows, finite {bool(np.all(np.isfinite(d.pred_rr_bpm)) and np.all(np.isfinite(d.tachy_score)))}")
        shutil.rmtree(out / "models")
        for role in ROLES:                       # stand-ins: registered primary seeds, so every estimate is a registered value
            for k in range(C.N_FOLDS):
                for s in SEEDS:
                    src = C.OUT / "models" / "primary" / f"outer{k}" / f"seed{s}"
                    dst = out / "models" / role / f"outer{k}" / f"seed{s}"; dst.mkdir(parents=True)
                    d = A18.rd(src / "predictions.csv"); d["role"] = role; d.to_csv(dst / "predictions.csv", index=False)
                    C.write_new_json(dst / "DONE.json", {"stand_in": True})
        analyze(out, cohort, outer, log)
        log("[A22 check] stand-in analysis written")
    elif a.part == "fit":
        run_fits(out, cohort, outer, log, list(ROLES))
    elif a.part == "analyze":
        analyze(out, cohort, outer, log)
        # determinism repeat: refit outer0/seed0 of each role
        rep = {}
        for role, chans in ROLES.items():
            plan, Xtr, Ytr, Xte, _, thr = fold_data(0, cohort, outer, chans)
            pr, pb, _, _ = fit_predict(Xtr, Ytr, Xte, thr, 0, len(chans))
            sv = A18.rd(out / "models" / role / "outer0" / "seed0" / "predictions.csv")
            rep[role] = float(max(np.max(np.abs(pr - sv.pred_rr_bpm.to_numpy(float))), np.max(np.abs(pb - sv.tachy_score.to_numpy(float)))))
        C.write_new_json(adir(out) / "analysis_checks.json", {"repeat_max_abs_diff_by_role": rep,
                                                              "repeat_passes": max(rep.values()) <= TOL_REPRO,
                                                              "addendum_sha256": sha, "git": C.git_info()["commit"],
                                                              "finished_utc": C.now_utc()})
        log(f"[A22] determinism repeat max |difference| {max(rep.values()):.2e}")
    else:
        analyze_prism(out, cohort, log)
    log(f"[A22] {a.part} done ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
