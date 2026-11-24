"""Addendum A8 (analysis_protocol_addendum_A8.yaml): external rate-accuracy check of the frozen clean system on the
local AIR-125 and AIR-400 infant videos (no tachypneic infant; descriptive only).

    python scripts/rerun_v2/rv2_external_air.py extract   # runner stage a8_air_extract: flow once per clip, 5 extractors
    python scripts/rerun_v2/rv2_external_air.py analyze   # 30 primary RespSalience models -> metrics (CPU)
    ... --out <dir> --models-root <dir> --sig-root <dir> --ckpt <one legacy checkpoint> --limit N   (stand-ins only)
Signals go to data/air_signals_rv2/outer{k}/ (new files only); results to <out>/addendum_A8/.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np                  # noqa: E402
import pandas as pd                 # noqa: E402
import rv2_common as C              # noqa: E402

ADDENDUM = HERE / "analysis_protocol_addendum_A8.yaml"
AIR = C.ROOT / "external" / "air-400"
MANIFESTS = {"AIR-125": C.ROOT / "data" / "organized" / "respiratory_benchmark_lodo_air-125_test.json",
             "AIR-400": C.ROOT / "data" / "organized" / "respiratory_benchmark_lodo_air-400_test.json"}
SIG_ROOT = C.ROOT / "data" / "air_signals_rv2"
FS_OUT, N_OUT, THR = 25.0, 1440, 50.0
LOW_HZ, HIGH_HZ = 0.20, 1.70
PRE = {'DO_DOWNSAMPLE_BEFORE_PREPROCESS': True, 'DOWNSAMPLE_SIZE_BEFORE_PREPROCESS': [320, 180],
       'DATA_NORMALIZE_TYPE': 'Standardized', 'LABEL_NORMALIZE_TYPE': 'DiffNormalized', 'FLOW_NORMALIZE_TYPE': 'Standardized',
       'DO_CHUNK': True, 'CHUNK_LENGTH': 180, 'DO_CROP_INFANT_REGION': True, 'DYNAMIC_DETECTION': True,
       'DYNAMIC_DETECTION_FREQUENCY': 10, 'INFANT_REGION': 'Body', 'BODY_CONF_THRESHOLD': 0.25, 'FACE_CONF_THRESHOLD': 0.5,
       'CHEST_SHIFT_ALPHA': 0.2, 'DO_OPTICAL_FLOW': True, 'OF_METHOD': 'coarse2fine',
       'DO_DOWNSAMPLE_BEFORE_TRAINING': True, 'DOWNSAMPLE_SIZE_BEFORE_TRAINING': [96, 96]}


def adir(a) -> Path:
    return Path(a.out) / "addendum_A8"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A8.yaml differs from the copy used for earlier addendum outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def clip_list():
    inc, exc = [], []
    for ds, mf in MANIFESTS.items():
        for e in json.loads(Path(mf).read_text(encoding="utf-8")):
            name = f"{e['dataset']}_{e['subject_id']}_{e['video_id']}"
            p = e.get("full_path")
            if e.get("gt_rr_bpm") is None:
                exc.append({"clip": name, "dataset": ds, "reason": "no reference rate"}); continue
            if not p or not os.path.exists(p):
                exc.append({"clip": name, "dataset": ds, "reason": "video missing"}); continue
            inc.append({"clip": name, "dataset": ds, "subject": f"{ds}_{e['subject_id']}", "gt": float(e["gt_rr_bpm"]),
                        "age_months": e.get("age_months"), "path": p})
    return inc, exc


def make_config(video_file, runtime_dir):
    return {'NAME': 'rv2_air', 'MODEL': {'NAME': 'EfficientPhys', 'IN_CHANNELS': 3, 'FRAME_DEPTH': 10, 'DROP_RATE': 0.2,
                                         'LOSS': 'psd_mse'},
            'DATA_PATH': {'BODY_DETECTOR_PATH': str(C.ROOT / 'data' / 'yolov8m.pt'),
                          'FACE_DETECTOR_PATH': str(C.ROOT / 'data' / 'yolov8n-face.pt'),
                          'OUTPUT_DIR': str(runtime_dir), 'VIDEO_FILE': video_file},
            'TEST': {'DATA': {'INFANT_FLAG': True, 'DATASET': 'AIR', 'DATA_FORMAT': 'NDCHW', 'PREPROCESS': PRE}},
            'INFERENCE': {'BATCH_SIZE': 8, 'EVALUATION_METHOD': 'FFT', 'USE_POST_PROCESS': True},
            'LOGGING': {'USE_WANDB': False}}


def extractor_checkpoints(a):
    if a.ckpt:                                           # stand-ins only: one checkpoint for every fold
        return {k: (Path(a.ckpt), "standin") for k in range(5)}
    out = {}
    for k in range(5):
        run = C.OUT / "extractors" / f"outer{k}"
        done, prov = run / "DONE.json", run / "provenance.json"
        if not done.is_file() or not prov.is_file():
            C.stop(f"A8: extractor outer{k} has no DONE.json or provenance.json")
        # rv2_extractor.py records the checkpoint hash in provenance.json and provenance.json's hash in DONE.json
        if C.sha256_file(prov) != json.loads(done.read_text(encoding="utf-8"))["provenance_sha256"]:
            C.stop(f"A8: outer{k} provenance.json does not match the provenance_sha256 in its DONE.json")
        want = json.loads(prov.read_text(encoding="utf-8"))["final_epoch_checkpoint_sha256"]
        hits = sorted(glob.glob(str(run / "**" / "EfficientPhys_Epoch14.pth"), recursive=True))
        if len(hits) != 1:
            C.stop(f"A8: expected one EfficientPhys_Epoch14.pth under {run}, found {len(hits)}")
        sha = C.sha256_file(hits[0])
        if sha != want:
            C.stop(f"A8: outer{k} final-epoch checkpoint sha {sha[:12]} != provenance.json {want[:12]}")
        out[k] = (Path(hits[0]), sha)
    return out


def stage_extract(a):
    marker = adir(a) / "extract_DONE.json"
    if marker.exists():
        print("A8 extract already done"); return
    os.environ.setdefault("PEDRR_FLOW_WORKERS", "4")
    sys.path.insert(0, str(AIR)); os.chdir(AIR)
    import torch
    from torch.utils.data import DataLoader
    import processors.pre_processor as _pp
    _pp.cpu_count = lambda: int(os.environ.get("PEDRR_FLOW_WORKERS", "4"))
    from dataloaders.inference_dataset import InferenceDataset
    import infer as air_infer
    from infer import build_model, run_inference
    from main import set_random_seeds
    from processors.post_processor import PostProcessor
    import logging

    class FixedBandPP(PostProcessor):               # frozen extractor post-processing at the clip's native rate
        def post_process(self, sig, fs=30, diff_flag=True, infant_flag=None, use_bandpass=True, eval_method="FFT"):
            p = sig.detach().cpu().numpy().ravel()
            p = self._detrend_signal(np.cumsum(p) if diff_flag else p, 100)
            if use_bandpass:
                p = self._bandpass_filter(p, fs, LOW_HZ, HIGH_HZ)
            return p, float(self._calculate_fft_rr(p, fs, LOW_HZ, HIGH_HZ))
    air_infer.PostProcessor = FixedBandPP
    logging.basicConfig(level=logging.ERROR); logger = logging.getLogger("rv2_air"); logger.setLevel(logging.ERROR)

    inc, exc = clip_list()
    if a.limit:
        inc = inc[:a.limit]
    ck = extractor_checkpoints(a)
    rt = adir(a) / "air_runtime"
    models = {}
    for k, (path, _) in ck.items():
        sd = torch.load(path, map_location="cpu")
        sd = {(kk[7:] if kk.startswith("module.") else kk): v for kk, v in sd.items()}
        m = build_model(make_config(inc[0]["path"], rt), logger)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if missing or unexpected:
            C.stop(f"A8: extractor outer{k} state_dict mismatch (missing {len(missing)}, unexpected {len(unexpected)})")
        models[k] = m.eval()
    sig_root = Path(a.sig_root)
    status = adir(a) / "extract_status.jsonl"
    for i, c in enumerate(inc):
        outs = [sig_root / f"outer{k}" / f"{c['clip']}.npz" for k in range(5)]
        if all(o.exists() for o in outs):
            continue
        t0 = time.time()
        try:
            set_random_seeds(100)
            ds = InferenceDataset(make_config(c["path"], rt), c["path"])          # coarse2fine once per clip
            fps = float(ds.fs)
            loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
            for k in range(5):
                res = run_inference(make_config(c["path"], rt), models[k], loader, logger)
                w = np.asarray(res["pred_seq"], dtype=np.float64).ravel()
                t_nat = np.arange(len(w)) / fps
                t25 = np.arange(0.0, t_nat[-1] + 1e-9, 1.0 / FS_OUT)
                w25 = np.interp(t25, t_nat, w)
                if len(w25) < N_OUT:
                    raise ValueError(f"waveform {len(w25) / FS_OUT:.1f} s < 57.6 s")
                outs[k].parent.mkdir(parents=True, exist_ok=True)
                tmp = outs[k].with_name(outs[k].stem + ".tmp.npz")
                np.savez_compressed(tmp, flow=w25[:N_OUT].astype(np.float32), flow_native=w.astype(np.float32),
                                    fps=np.float32(fps), gt=np.float32(c["gt"]), clip=c["clip"], dataset=c["dataset"],
                                    subject=c["subject"], rv2_extractor_id=f"outer{k}", rv2_extractor_ckpt_sha256=ck[k][1])
                os.replace(tmp, outs[k])
            rec = {"clip": c["clip"], "status": "ok", "fps": fps, "seconds": round(time.time() - t0, 1)}
        except Exception as ex:                          # recorded, never dropped silently
            rec = {"clip": c["clip"], "status": "failed", "error": f"{type(ex).__name__}: {ex}"[:300]}
        with open(status, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[A8] {i + 1}/{len(inc)} {c['clip']} {rec['status']} {rec.get('seconds', '')}", flush=True)
    recs = [json.loads(l) for l in status.read_text(encoding="utf-8").splitlines()] if status.exists() else []
    last = {r["clip"]: r for r in recs}
    C.write_new_json(marker, {"included": len(inc), "excluded": exc, "ok": sum(r["status"] == "ok" for r in last.values()),
                              "failed": [r for r in last.values() if r["status"] != "ok"],
                              "extractor_checkpoints": {k: str(v[0]) for k, v in ck.items()},
                              "finished_utc": C.now_utc(), "limit": a.limit})
    print(f"A8 extract: {len(inc)} clips")


def cluster_ci(df, fn, n_boot, seed=20261120):
    subs = df["subject"].unique(); g = {s: np.flatnonzero(df["subject"].to_numpy() == s) for s in subs}
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n_boot):
        idx = np.concatenate([g[s] for s in rng.choice(subs, len(subs), replace=True)])
        vals.append(fn(df.iloc[idx]))
    v = np.asarray(vals, float); v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def stage_analyze(a, sha):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    import train_resp_salience_ssl as RS
    done = json.loads((adir(a) / "extract_DONE.json").read_text(encoding="utf-8"))
    inc, exc = clip_list()
    if done["limit"]:
        inc = inc[:done["limit"]]
    sig_root, mr = Path(a.sig_root), Path(a.models_root)
    ok = [c for c in inc if all((sig_root / f"outer{k}" / f"{c['clip']}.npz").exists() for k in range(5))]
    bins = torch.tensor(RS.BINS)
    fold_rate, fold_score = {}, {}
    for k in range(5):
        X = torch.tensor(np.stack([RS.prep(np.asarray(np.load(sig_root / f"outer{k}" / f"{c['clip']}.npz")["flow"], float))
                                   for c in ok]).astype(np.float32))
        rates, scores = [], []
        for s in range(6):
            ck = torch.load(mr / "primary" / f"outer{k}" / f"seed{s}" / "resp_salience_final.pt", map_location="cpu")
            enc, head = RS.Encoder(), RS.SalHead()
            enc.load_state_dict(ck["encoder_state_dict"]); head.load_state_dict(ck["head_state_dict"]); enc.eval(); head.eval()
            with torch.no_grad():
                sal = head(enc(X.unsqueeze(1))); saln = sal / (sal.sum(1, keepdim=True) + 1e-8)
                rates.append((saln * bins).sum(1).numpy()); scores.append(saln[:, bins >= THR].sum(1).numpy())
        fold_rate[k], fold_score[k] = np.mean(rates, 0), np.mean(scores, 0)
    P = pd.DataFrame({"clip": [c["clip"] for c in ok], "dataset": [c["dataset"] for c in ok], "subject": [c["subject"] for c in ok],
                      "gt_rr_bpm": [c["gt"] for c in ok]})
    for k in range(5):
        P[f"rate_fold{k}"] = fold_rate[k]; P[f"score_fold{k}"] = fold_score[k]
    P["pred_rr_bpm"] = np.mean([fold_rate[k] for k in range(5)], 0); P["tachy_score"] = np.mean([fold_score[k] for k in range(5)], 0)
    mets = {"mae": lambda d: float((d.pred_rr_bpm - d.gt_rr_bpm).abs().mean()),
            "rmse": lambda d: float(np.sqrt(((d.pred_rr_bpm - d.gt_rr_bpm) ** 2).mean())),
            "bias": lambda d: float((d.pred_rr_bpm - d.gt_rr_bpm).mean()),
            "pearson_r": lambda d: float(np.corrcoef(d.pred_rr_bpm, d.gt_rr_bpm)[0, 1]) if len(d) > 2 else np.nan,
            "spearman_rho": lambda d: float(d.pred_rr_bpm.rank().corr(d.gt_rr_bpm.rank())) if len(d) > 2 else np.nan,
            "within_5bpm": lambda d: float(((d.pred_rr_bpm - d.gt_rr_bpm).abs() <= 5).mean()),
            "alert_rate_who_rule": lambda d: float((d.pred_rr_bpm >= THR).mean()),
            "alert_rate_score_0.5": lambda d: float((d.tachy_score >= 0.5).mean())}
    rows = []
    for ds, d in (("AIR-125", P[P.dataset == "AIR-125"]), ("AIR-400", P[P.dataset == "AIR-400"]), ("pooled", P)):
        if not len(d):
            continue
        for m, fn in mets.items():
            lo, hi = cluster_ci(d.reset_index(drop=True), fn, a.n_boot)
            rows.append({"dataset": ds, "n_clips": len(d), "n_infants": d.subject.nunique(), "metric": m, "value": fn(d),
                         "ci_low": lo, "ci_high": hi})
    M = pd.DataFrame(rows)
    spread = pd.DataFrame([{"dataset": ds, "fold": k, "mae": float((d[f"rate_fold{k}"] - d.gt_rr_bpm).abs().mean())}
                           for ds, d in (("AIR-125", P[P.dataset == "AIR-125"]), ("AIR-400", P[P.dataset == "AIR-400"])) if len(d)
                           for k in range(5)])
    C.write_new_csv(adir(a) / "external_predictions.csv", P)
    C.write_new_csv(adir(a) / "external_metrics.csv", M)
    C.write_new_csv(adir(a) / "external_fold_spread.csv", spread)
    C.write_new_json(adir(a) / "external_counts.json", {"included": len(inc), "analysed": len(ok), "excluded": exc,
                                                         "failed": done["failed"]})
    mf = pd.DataFrame([{"claim_id": f"A8|{r.dataset}|{r.metric}", "analysis": "addendum A8 external rate check (descriptive)",
                        "method": "frozen clean system; infant cluster bootstrap", "cohort": r.dataset, "n": r.n_clips,
                        "metric": r.metric, "value": r.value, "ci_low": r.ci_low, "ci_high": r.ci_high, "age_band": "infants",
                        "p_value": np.nan, "source_table": "addendum_A8/external_metrics.csv"} for r in M.itertuples()])
    mf["script_commit"] = C.git_info()["commit"]; mf["addendum_sha256"] = sha; mf["figure_or_table_target"] = "external check (supplement)"
    C.write_new_csv(adir(a) / "results_manifest_addendum_A8.csv", mf)
    print(M.pivot_table(index="metric", columns="dataset", values="value").to_string())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "analyze"])
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--models-root", default=str(C.OUT / "models"))
    ap.add_argument("--sig-root", default=str(SIG_ROOT))
    ap.add_argument("--ckpt", default="", help="stand-ins only: one extractor checkpoint for all folds")
    ap.add_argument("--limit", type=int, default=0, help="stand-ins only")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    if Path(a.out).resolve() == C.OUT.resolve() and (a.ckpt or a.limit or a.n_boot != 10000
                                                    or Path(a.sig_root).resolve() != SIG_ROOT.resolve()
                                                    or Path(a.models_root).resolve() != (C.OUT / "models").resolve()):
        C.stop("real outputs refuse every override")
    sha = record_protocol(a)
    if a.stage == "extract":
        stage_extract(a)
    else:
        stage_analyze(a, sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
