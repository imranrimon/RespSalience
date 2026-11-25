"""Addendum A8R (analysis_protocol_addendum_A8R.yaml, deviation D24): the A8 clips lost to 180-frame chunking.

A8 (rv2_external_air.py) cuts each preprocessed clip into 180-frame chunks and drops the frames after the last full
chunk (external/air-400 PreProcessor._chunk). At 10 fps that is up to 17.9 s, so 60-s clips kept 54 s and failed the
registered 57.6-s minimum (215 of 252 clips). For exactly those clips this wrapper reruns A8's pipeline unchanged and
adds ONE extra 180-frame chunk of the same preprocessed clip, run through each extractor as its own forward pass. It
starts at the last 10-frame block boundary of the frozen pass that leaves a full chunk before the clip ends, so on the
frames both passes see (before the frozen pass's last block) they compute the same outputs (audited). Its outputs for
the frozen pass's last block (contaminated there by the duplicated final frame A8 appends, through EfficientPhys's
temporal shifts) and for the frames after the last full chunk extend the frozen pass's raw output before A8's
post-processing. Everything else is A8's code, imported, never edited.

    python scripts/rerun_v2/rv2_external_air_recover.py extract   # runner stage a8r_air_recover (CPU flow, ~4 h)
    python scripts/rerun_v2/rv2_external_air_recover.py analyze   # recovered + combined metrics (CPU)
    ... --out <dir> --sig-root <dir> --clips a,b --main-only --n-boot N                       (tests only)
Signals go to data/air_signals_rv2_recover/outer{k}/ (new files only); results to <out>/addendum_A8R/.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np                  # noqa: E402
import pandas as pd                 # noqa: E402
import rv2_common as C              # noqa: E402
import rv2_external_air as A8       # noqa: E402  frozen A8 (commits a895409, 6ee563b)

ADDENDUM = HERE / "analysis_protocol_addendum_A8R.yaml"
SIG_ROOT = C.ROOT / "data" / "air_signals_rv2_recover"
A8_DIR = C.OUT / "addendum_A8"
LEN_ERR = re.compile(r"^ValueError: waveform \d+\.\d s < 57\.6 s$")
N_TARGETS = 215                     # A8's registered length failures (deviations log, 2026-11-25)
CHECK_CLIP = "AIR-400_S07_01"       # an A8-analysed clip (904 frames at 15 fps)
CHECK_TOL = 1e-5                    # max |difference| / SD allowed between the frozen pass here and A8's saved waveform
OVERLAP_TOL = 1e-2                  # max |difference| / SD allowed between the two passes on the frames both see: they run
#                                     the same frames in GPU batches of different sizes (TF32), 1e-4-4e-4 SD in the tests
METRICS = {"mae": lambda d: float((d.pred_rr_bpm - d.gt_rr_bpm).abs().mean()),          # A8's metrics, verbatim
           "rmse": lambda d: float(np.sqrt(((d.pred_rr_bpm - d.gt_rr_bpm) ** 2).mean())),
           "bias": lambda d: float((d.pred_rr_bpm - d.gt_rr_bpm).mean()),
           "pearson_r": lambda d: float(np.corrcoef(d.pred_rr_bpm, d.gt_rr_bpm)[0, 1]) if len(d) > 2 else np.nan,
           "spearman_rho": lambda d: float(d.pred_rr_bpm.rank().corr(d.gt_rr_bpm.rank())) if len(d) > 2 else np.nan,
           "within_5bpm": lambda d: float(((d.pred_rr_bpm - d.gt_rr_bpm).abs() <= 5).mean()),
           "alert_rate_who_rule": lambda d: float((d.pred_rr_bpm >= A8.THR).mean()),
           "alert_rate_score_0.5": lambda d: float((d.tachy_score >= 0.5).mean())}


def adir(a) -> Path:
    return Path(a.out) / "addendum_A8R"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A8R.yaml differs from the copy used for earlier A8R outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def registered_targets() -> list:
    """A8's length failures, read from A8's own record; any other failure or count means the inputs changed."""
    done = json.loads((A8_DIR / "extract_DONE.json").read_text(encoding="utf-8"))
    bad = [r for r in done["failed"] if not LEN_ERR.match(r.get("error", ""))]
    if bad:
        C.stop(f"A8R: A8 recorded failures other than the length check: {bad[:3]}")
    clips = [r["clip"] for r in done["failed"]]
    if len(clips) != N_TARGETS or len(set(clips)) != N_TARGETS:
        C.stop(f"A8R: expected {N_TARGETS} A8 length failures, found {len(clips)}")
    return clips


def stage_extract(a):
    marker = adir(a) / "extract_DONE.json"
    if marker.exists():
        print("A8R extract already done"); return
    targets = registered_targets()
    inc, _ = A8.clip_list()
    by = {c["clip"]: c for c in inc}
    if set(targets) - set(by):
        C.stop("A8R: an A8 failure is no longer in A8's clip list")
    todo = [c for c in inc if c["clip"] in set(targets)]                # A8's order
    if a.clips:                                                          # tests only
        todo = [by[x] for x in a.clips.split(",")]
    # -- A8's extraction set-up, verbatim (rv2_external_air.stage_extract) ------------------------------------------
    os.environ.setdefault("PEDRR_FLOW_WORKERS", "4")
    sys.path.insert(0, str(A8.AIR)); os.chdir(A8.AIR)
    import torch
    from torch.utils.data import DataLoader, Subset
    import processors.pre_processor as _pp
    _pp.cpu_count = lambda: int(os.environ.get("PEDRR_FLOW_WORKERS", "4"))
    from dataloaders.inference_dataset import InferenceDataset
    import infer as air_infer
    from infer import build_model, run_inference
    from main import set_random_seeds
    from processors.post_processor import PostProcessor
    import logging
    logging.basicConfig(level=logging.ERROR); logger = logging.getLogger("rv2_air"); logger.setLevel(logging.ERROR)

    # -- the one addition: one extra 180-frame chunk after A8's full chunks ------------------------------------------
    # EfficientPhys mixes neighbouring frames only inside fixed blocks of FRAME_DEPTH frames counted from the start of a
    # pass, so the extra chunk starts on a block boundary of the frozen pass: the last one that leaves a full chunk
    # before the clip ends. On the frames both passes see, the two passes then compute the same outputs (audited below).
    frozen_chunk, state, raw = _pp.PreProcessor._chunk, {}, {}
    seg = int(A8.make_config("", adir(a))["MODEL"]["FRAME_DEPTH"])

    def chunk_with_tail(self, frames, labels):
        clips, labs = frozen_chunk(self, frames, labels)                 # A8's full chunks, unchanged
        n, L = int(frames.shape[0]), int(self.chunk_length)
        if L % seg:
            C.stop(f"A8R: chunk length {L} is not a multiple of the {seg}-frame block")
        k = n // L
        s = (n - L) // seg * seg if k > 0 else 0                          # start of the extra chunk
        gain = s + L - k * L if k > 0 else 0                              # frames it adds after the last full chunk
        state.update(n=n, k=k, r=n - k * L, L=L, s=s, gain=gain)
        if gain <= 0:
            return clips, labs
        return (np.concatenate([clips, frames[s:s + L][None]], 0), np.concatenate([labs, labels[s:s + L][None]], 0))
    _pp.PreProcessor._chunk = chunk_with_tail

    class TailCapture(PostProcessor):    # the extra chunk's raw frame-difference output; no post-processing
        def post_process(self, sig, fs=30, diff_flag=True, infant_flag=None, use_bandpass=True, eval_method="FFT"):
            raw["tail"] = sig.detach().cpu().numpy().ravel()
            return raw["tail"], float("nan")

    class StitchedPP(PostProcessor):     # A8's FixedBandPP, applied after the stitch
        def post_process(self, sig, fs=30, diff_flag=True, infant_flag=None, use_bandpass=True, eval_method="FFT"):
            p = sig.detach().cpu().numpy().ravel()
            raw["main"] = p
            if raw.get("tail") is not None:
                # A8 appends a copy of the last frame to each pass, so the frozen pass's final difference is zero, and
                # EfficientPhys's temporal shifts (4 layers, one frame each) spread it to earlier frames of that pass's
                # last block. That whole block and every frame the extra chunk adds come from the extra chunk, where
                # those frames have their real neighbours
                cut = state["k"] * state["L"] - seg
                p = np.concatenate([p[:cut], raw["tail"][cut - state["s"]:]])
            p = self._detrend_signal(np.cumsum(p) if diff_flag else p, 100)
            if use_bandpass:
                p = self._bandpass_filter(p, fs, A8.LOW_HZ, A8.HIGH_HZ)
            return p, float(self._calculate_fft_rr(p, fs, A8.LOW_HZ, A8.HIGH_HZ))

    ck = A8.extractor_checkpoints(a)
    rt = adir(a) / "air_runtime"
    models = {}
    for k, (path, _) in ck.items():                                      # A8's model loading, verbatim
        sd = torch.load(path, map_location="cpu")
        sd = {(kk[7:] if kk.startswith("module.") else kk): v for kk, v in sd.items()}
        m = build_model(A8.make_config(todo[0]["path"], rt), logger)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if missing or unexpected:
            C.stop(f"A8R: extractor outer{k} state_dict mismatch (missing {len(missing)}, unexpected {len(unexpected)})")
        models[k] = m.eval()

    def process(c, use_tail):
        set_random_seeds(100)
        state.clear()
        ds = InferenceDataset(A8.make_config(c["path"], rt), c["path"])  # coarse2fine once per clip
        fps, n, kf, r, L, s0, gain = (float(ds.fs), state["n"], state["k"], state["r"], state["L"], state["s"],
                                      state["gain"])
        has_tail = gain > 0
        if len(ds) != kf + int(has_tail):
            C.stop(f"A8R: {c['clip']} has {len(ds)} chunks, expected {kf + int(has_tail)}")
        main = DataLoader(Subset(ds, list(range(kf))), batch_size=8, shuffle=False, num_workers=0)
        tail = DataLoader(Subset(ds, [kf]), batch_size=8, shuffle=False, num_workers=0) if (use_tail and has_tail) else None
        waves, diag = [], []
        for k in range(5):
            raw.clear()
            if tail is not None:
                air_infer.PostProcessor = TailCapture
                run_inference(A8.make_config(c["path"], rt), models[k], tail, logger)
                if len(raw["tail"]) != L:
                    C.stop(f"A8R: {c['clip']} extra chunk gave {len(raw['tail'])} outputs, expected {L}")
            air_infer.PostProcessor = StitchedPP
            res = run_inference(A8.make_config(c["path"], rt), models[k], main, logger)
            w = np.asarray(res["pred_seq"], dtype=np.float64).ravel()
            want = kf * L + (gain if tail is not None else 0)
            if len(raw["main"]) != kf * L or len(w) != want:
                C.stop(f"A8R: {c['clip']} outer{k}: {len(raw['main'])} frozen / {len(w)} stitched outputs, expected "
                       f"{kf * L} / {want}")
            d = {}
            if tail is not None:                     # audit: frames both passes see, before the frozen pass's last block
                ov = max(kf * L - seg - s0, 0)
                x, y = raw["main"][s0:s0 + ov], raw["tail"][:ov]
                dev = float(np.max(np.abs(x - y)) / (np.std(raw["main"]) + 1e-12)) if ov > 0 else float("nan")
                xb, yb = raw["main"][kf * L - seg:kf * L], raw["tail"][kf * L - seg - s0:kf * L - s0]
                d = {"overlap_frames": int(ov), "overlap_max_abs_diff_over_sd": dev,   # + the replaced last block
                     "last_block_max_abs_diff_over_sd": float(np.max(np.abs(xb - yb)) / (np.std(raw["main"]) + 1e-12))}
                if ov >= 10:
                    d["overlap_corr"] = float(np.corrcoef(x, y)[0, 1])
                if ov > 0 and not dev <= OVERLAP_TOL:
                    C.stop(f"A8R: {c['clip']} outer{k}: the extra chunk's outputs differ from the frozen pass's on the "
                           f"{ov} frames both see (max |diff| {dev:.3g} SD > {OVERLAP_TOL})")
            waves.append(w); diag.append(d)
        return fps, n, kf, r, s0, gain, waves, diag

    # -- built-in check: without the extra chunk, the frozen pass here must reproduce A8's saved waveform -----------
    check = {"clip": CHECK_CLIP, "skipped": bool(a.skip_check)}
    if not a.skip_check:
        fps, n, kf, r, _, _, waves, _ = process(by[CHECK_CLIP], use_tail=False)
        devs = []
        for k in range(5):
            ref = np.load(A8.SIG_ROOT / f"outer{k}" / f"{CHECK_CLIP}.npz")
            rn = np.asarray(ref["flow_native"], np.float64)
            if len(rn) != len(waves[k]):
                C.stop(f"A8R check: outer{k} length {len(waves[k])} != A8's {len(rn)}")
            devs.append(float(np.max(np.abs(waves[k] - rn)) / (np.std(rn) + 1e-12)))
        check.update({"n_frames": n, "full_chunks": kf, "leftover_frames": r,
                      "max_abs_diff_over_sd_per_extractor": devs, "tolerance": CHECK_TOL})
        if max(devs) > CHECK_TOL:
            C.stop(f"A8R check FAILED on {CHECK_CLIP}: max |diff|/SD {max(devs):.3g} > {CHECK_TOL}")
        print(f"[A8R] check passed on {CHECK_CLIP}: max |diff|/SD {max(devs):.2e}", flush=True)

    sig_root = Path(a.sig_root)
    status = adir(a) / "extract_status.jsonl"
    for i, c in enumerate(todo):
        outs = [sig_root / f"outer{k}" / f"{c['clip']}.npz" for k in range(5)]
        if all(o.exists() for o in outs):
            continue
        t0 = time.time()
        try:
            fps, n, kf, r, s0, gain, waves, diag = process(c, use_tail=not a.main_only)
            w25s = []
            for w in waves:                                              # A8's resampling and length rule
                t_nat = np.arange(len(w)) / fps
                t25 = np.arange(0.0, t_nat[-1] + 1e-9, 1.0 / A8.FS_OUT)
                w25s.append(np.interp(t25, t_nat, w))
                if len(w25s[-1]) < A8.N_OUT:
                    raise ValueError(f"waveform {len(w25s[-1]) / A8.FS_OUT:.1f} s < 57.6 s")
            for k in range(5):                                           # A8's file, plus the chunk bookkeeping
                w, w25 = waves[k], w25s[k]
                outs[k].parent.mkdir(parents=True, exist_ok=True)
                tmp = outs[k].with_name(outs[k].stem + ".tmp.npz")
                np.savez_compressed(tmp, flow=w25[:A8.N_OUT].astype(np.float32), flow_native=w.astype(np.float32),
                                    fps=np.float32(fps), gt=np.float32(c["gt"]), clip=c["clip"], dataset=c["dataset"],
                                    subject=c["subject"], rv2_extractor_id=f"outer{k}", rv2_extractor_ckpt_sha256=ck[k][1],
                                    n_frames=np.int32(n), full_chunks=np.int32(kf), leftover_frames=np.int32(r),
                                    extra_chunk_start=np.int32(s0), frames_added=np.int32(0 if a.main_only else gain),
                                    a8r_extra_chunk=np.bool_(not a.main_only and gain > 0))
                os.replace(tmp, outs[k])
            rec = {"clip": c["clip"], "status": "ok", "fps": fps, "n_frames": n, "full_chunks": kf, "leftover_frames": r,
                   "extra_chunk_start": s0, "frames_added": 0 if a.main_only else gain,
                   "seconds": round(time.time() - t0, 1), "overlap": diag}
        except C.StopCondition:                  # a structural check of this wrapper failed: stop, never record as a clip
            raise
        except Exception as ex:                  # a clip's own failure: recorded, never dropped silently
            rec = {"clip": c["clip"], "status": "failed", "error": f"{type(ex).__name__}: {ex}"[:300],
                   "n_frames": state.get("n"), "leftover_frames": state.get("r")}
        with open(status, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[A8R] {i + 1}/{len(todo)} {c['clip']} {rec['status']} {rec.get('seconds', rec.get('error', ''))}",
              flush=True)
    recs = [json.loads(l) for l in status.read_text(encoding="utf-8").splitlines()] if status.exists() else []
    last = {r["clip"]: r for r in recs}
    C.write_new_json(marker, {"targets": len(todo), "target_source": str(A8_DIR / "extract_DONE.json"),
                              "a8_extract_done_sha256": C.sha256_file(A8_DIR / "extract_DONE.json"),
                              "ok": sum(r["status"] == "ok" for r in last.values()),
                              "failed": [r for r in last.values() if r["status"] != "ok"],
                              "check": check, "extractor_checkpoints": {k: [str(v[0]), v[1]] for k, v in ck.items()},
                              "finished_utc": C.now_utc(), "clips_override": a.clips, "main_only": a.main_only})
    print(f"A8R extract: {len(todo)} clips")


def predict(rows, mr: Path) -> pd.DataFrame:
    """A8's prediction code (rv2_external_air.stage_analyze), verbatim, for any list of (clip, npz paths)."""
    import torch
    import train_resp_salience_ssl as RS
    bins = torch.tensor(RS.BINS)
    fold_rate, fold_score = {}, {}
    for k in range(5):
        X = torch.tensor(np.stack([RS.prep(np.asarray(np.load(r["npz"][k])["flow"], float)) for r in rows]).astype(np.float32))
        rates, scores = [], []
        for s in range(6):
            ck = torch.load(mr / "primary" / f"outer{k}" / f"seed{s}" / "resp_salience_final.pt", map_location="cpu")
            enc, head = RS.Encoder(), RS.SalHead()
            enc.load_state_dict(ck["encoder_state_dict"]); head.load_state_dict(ck["head_state_dict"]); enc.eval(); head.eval()
            with torch.no_grad():
                sal = head(enc(X.unsqueeze(1))); saln = sal / (sal.sum(1, keepdim=True) + 1e-8)
                rates.append((saln * bins).sum(1).numpy()); scores.append(saln[:, bins >= A8.THR].sum(1).numpy())
        fold_rate[k], fold_score[k] = np.mean(rates, 0), np.mean(scores, 0)
    P = pd.DataFrame({"clip": [r["clip"] for r in rows], "dataset": [r["dataset"] for r in rows],
                      "subject": [r["subject"] for r in rows], "gt_rr_bpm": [r["gt"] for r in rows]})
    for k in range(5):
        P[f"rate_fold{k}"] = fold_rate[k]; P[f"score_fold{k}"] = fold_score[k]
    P["pred_rr_bpm"] = np.mean([fold_rate[k] for k in range(5)], 0); P["tachy_score"] = np.mean([fold_score[k] for k in range(5)], 0)
    return P


def metrics(P: pd.DataFrame, n_boot: int) -> tuple:
    rows = []
    for ds, d in (("AIR-125", P[P.dataset == "AIR-125"]), ("AIR-400", P[P.dataset == "AIR-400"]), ("pooled", P)):
        if not len(d):
            continue
        for m, fn in METRICS.items():
            lo, hi = A8.cluster_ci(d.reset_index(drop=True), fn, n_boot)
            rows.append({"dataset": ds, "n_clips": len(d), "n_infants": d.subject.nunique(), "metric": m, "value": fn(d),
                         "ci_low": lo, "ci_high": hi})
    spread = [{"dataset": ds, "fold": k, "mae": float((d[f"rate_fold{k}"] - d.gt_rr_bpm).abs().mean())}
              for ds, d in (("AIR-125", P[P.dataset == "AIR-125"]), ("AIR-400", P[P.dataset == "AIR-400"])) if len(d)
              for k in range(5)]
    return pd.DataFrame(rows), pd.DataFrame(spread)


def stage_analyze(a, sha):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    ex = json.loads((adir(a) / "extract_DONE.json").read_text(encoding="utf-8"))
    inc, exc = A8.clip_list()
    mr, sig_root = C.OUT / "models", Path(a.sig_root)
    # 1. A8's registered set, recomputed by this code: must equal A8's own outputs exactly
    a8_pred = pd.read_csv(A8_DIR / "external_predictions.csv")
    a8_met = pd.read_csv(A8_DIR / "external_metrics.csv")
    reg = [dict(c, npz=[A8.SIG_ROOT / f"outer{k}" / f"{c['clip']}.npz" for k in range(5)]) for c in inc
           if c["clip"] in set(a8_pred["clip"])]
    P_reg = predict(reg, mr)
    cols = [f"{p}_fold{k}" for k in range(5) for p in ("rate", "score")] + ["pred_rr_bpm", "tachy_score", "gt_rr_bpm"]
    if list(P_reg["clip"]) != list(a8_pred["clip"]):
        C.stop("A8R: the registered A8 clips are not reproduced in A8's order")
    # compared as A8 wrote them (C.write_new_csv): the scores are float32, so A8's file holds their shortest float32 text
    P_txt = pd.read_csv(io.StringIO(P_reg.to_csv(index=False, lineterminator="\n")))
    pred_dev = float(np.max(np.abs(P_txt[cols].to_numpy(float) - a8_pred[cols].to_numpy(float))))
    M_reg, _ = metrics(P_reg, a.n_boot)
    key = ["dataset", "metric"]
    mm = M_reg.merge(a8_met, on=key, suffixes=("", "_a8"))
    if len(mm) != len(a8_met):
        C.stop("A8R: the registered A8 metrics are not reproduced row for row")
    met_dev = float(np.nanmax(np.abs(mm[["value", "ci_low", "ci_high"]].to_numpy(float)
                                     - mm[["value_a8", "ci_low_a8", "ci_high_a8"]].to_numpy(float))))
    if pred_dev > 1e-9 or (a.n_boot == 10000 and met_dev > 1e-9):
        C.stop(f"A8R: A8's registered result is not reproduced (predictions {pred_dev:.3g}, metrics {met_dev:.3g})")
    # 2. recovered clips and the combined set
    recs =[json.loads(l) for l in (adir(a) / "extract_status.jsonl").read_text(encoding="utf-8").splitlines()] \
        if (adir(a) / "extract_status.jsonl").exists() else []
    last = {r["clip"]: r for r in recs}
    rec_rows = [dict(c, npz=[sig_root / f"outer{k}" / f"{c['clip']}.npz" for k in range(5)]) for c in inc
                if last.get(c["clip"], {}).get("status") == "ok"]
    rec_rows = [r for r in rec_rows if all(Path(p).exists() for p in r["npz"])]
    if set(r["clip"] for r in rec_rows) & set(a8_pred["clip"]):
        C.stop("A8R: a recovered clip was already analysed by A8")
    tables, spreads, preds = [], [], [P_reg.assign(signal_set="A8 registered")]
    if rec_rows:
        P_rec = predict(rec_rows, mr)
        preds.append(P_rec.assign(signal_set="A8R recovered"))
        P_all = pd.concat(preds, ignore_index=True)
        for name, P in (("recovered", P_rec), ("combined", P_all)):
            M, S = metrics(P, a.n_boot)
            tables.append(M.assign(analysis_set=name)); spreads.append(S.assign(analysis_set=name))
    P_out = pd.concat(preds, ignore_index=True)
    M = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(
        columns=["dataset", "n_clips", "n_infants", "metric", "value", "ci_low", "ci_high", "analysis_set"])
    S = pd.concat(spreads, ignore_index=True) if spreads else pd.DataFrame(columns=["dataset", "fold", "mae", "analysis_set"])
    M = M[["analysis_set"] + [c for c in M.columns if c != "analysis_set"]]
    S = S[["analysis_set"] + [c for c in S.columns if c != "analysis_set"]]
    C.write_new_csv(adir(a) / "external_predictions.csv", P_out)
    C.write_new_csv(adir(a) / "external_metrics.csv", M)
    C.write_new_csv(adir(a) / "external_fold_spread.csv", S)
    C.write_new_json(adir(a) / "external_counts.json", {
        "included": len(inc), "excluded_no_reference": len(exc), "a8_analysed": len(reg), "targets": ex["targets"],
        "recovered": len(rec_rows), "still_failed": ex["failed"], "combined_analysed": len(reg) + len(rec_rows),
        "infants_combined": int(P_out.subject.nunique()),
        "a8_reproduction": {"max_abs_prediction_diff": pred_dev, "max_abs_metric_diff": met_dev, "n_boot": a.n_boot}})
    mf = pd.DataFrame([{"claim_id": f"A8R|{r.analysis_set}|{r.dataset}|{r.metric}",
                        "analysis": "addendum A8R external rate check, A8 clips recovered from 180-frame chunking (descriptive)",
                        "method": "frozen clean system + one block-aligned extra chunk; infant cluster bootstrap", "cohort": r.dataset,
                        "n": r.n_clips, "metric": r.metric, "value": r.value, "ci_low": r.ci_low, "ci_high": r.ci_high,
                        "age_band": "infants", "p_value": np.nan, "source_table": "addendum_A8R/external_metrics.csv"}
                       for r in M.itertuples()])
    if mf.empty:
        mf = pd.DataFrame(columns=["claim_id", "analysis", "method", "cohort", "n", "metric", "value", "ci_low",
                                   "ci_high", "age_band", "p_value", "source_table"])
    mf["script_commit"] = C.git_info()["commit"]; mf["addendum_sha256"] = sha
    mf["figure_or_table_target"] = "external check (supplement)"
    C.write_new_csv(adir(a) / "results_manifest_addendum_A8R.csv", mf)
    print(f"A8 reproduced (predictions {pred_dev:.1e}, metrics {met_dev:.1e}); recovered {len(rec_rows)} clips")
    if len(M):
        print(M.pivot_table(index="metric", columns=["analysis_set", "dataset"], values="value").to_string())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "analyze"])
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--sig-root", default=str(SIG_ROOT))
    ap.add_argument("--ckpt", default="", help="never used here; kept so A8.extractor_checkpoints sees the real path")
    ap.add_argument("--clips", default="", help="tests only: comma list of clips to process instead of the targets")
    ap.add_argument("--main-only", action="store_true", help="tests only: no extra chunk (A8's pipeline exactly)")
    ap.add_argument("--skip-check", action="store_true", help="tests only: skip the built-in reproduction check")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    if a.ckpt:
        C.stop("A8R runs only on the five clean extractors")
    if Path(a.out).resolve() == C.OUT.resolve() and (a.clips or a.main_only or a.skip_check or a.n_boot != 10000
                                                    or Path(a.sig_root).resolve() != SIG_ROOT.resolve()):
        C.stop("real outputs refuse every override")
    if Path(a.out).resolve() != C.OUT.resolve() and Path(a.sig_root).resolve() == SIG_ROOT.resolve():
        C.stop("tests must write signals outside data/air_signals_rv2_recover")
    sha = record_protocol(a)
    if a.stage == "extract":
        stage_extract(a)
    else:
        stage_analyze(a, sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
