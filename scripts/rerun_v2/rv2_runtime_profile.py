"""Model size and runtime of the screening pipeline and the comparators (descriptive engineering measurement; no outcome,
label or test statistic is involved, so it is not an analysis addendum).

Per 57.6-s recording, on the local workstation:
  A  video front end on five Pediatric-RR recordings (the first five children in subject-ID order): decoding, YOLOv8m
     body detection (every 10th frame), coarse-to-fine optical flow (4 worker processes, as in the study) and the rest of
     the frozen preprocessing, timed inside the vendored AIR-400 InferenceDataset
  B  the flow-waveform extractor (EfficientPhys motion branch, registered outer-fold-0 final-epoch weights) on the
     recording's eight 180-frame chunks, one chunk per forward
  C  RespSalience: one seed and the six-seed ensemble (registered outer-fold-0 weights), 1,440-sample input
  D  PRISM-Breath (registered outer-fold-0 checkpoint), one recording through its evaluation dataset (12-s input)
  E  the five published methods (fold-0 weights used in the paper) on the same chunks: DeepPhys, TS-CAN, EfficientPhys,
     VIRENet (AIR-400 code) and PhysFormer (rPPG-Toolbox)
Parameters count trainable tensors (batch-norm running statistics excluded); FLOPs from torch.utils.flop_counter
(multiply-add = 2 FLOPs; convolutions and matrix products only). Batch of one recording; GPU timings synchronised,
median and interquartile range over repeats after warm-up.

    python scripts/rerun_v2/rv2_runtime_profile.py                    # writes outputs/rerun_cleanouter_v2/runtime/
    python scripts/rerun_v2/rv2_runtime_profile.py --part networks    # reuse the front-end file, re-time the networks
"""
from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import statistics as st
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PEDRR_FLOW_WORKERS", "4")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np                  # noqa: E402
import pandas as pd                 # noqa: E402
import rv2_common as C              # noqa: E402

ROOT = C.ROOT
AIR = ROOT / "external" / "air-400"
RPPG = ROOT / "external" / "rPPG-Toolbox"
OUTD = C.OUT / "runtime"
N_VIDEOS = 5
GPU_WARM, GPU_REP, CPU_WARM, CPU_REP = 10, 50, 2, 10
MIN_RAM_START, MIN_RAM_CPU, RAM_KILL_GB = 2.0, 4.0, 1.0   # GB host RAM free
PUBLISHED = {"DeepPhys": ("pedrr_kfold_deepphys_100ep", "DeepPhys/DeepPhys_fold0/DeepPhys_best.pth"),
             "TSCAN": ("pedrr_kfold_tscan", "TSCAN/TSCAN_fold0/TSCAN_best.pth"),
             "EfficientPhys": ("pedrr_kfold_efficientphys", "EfficientPhys/eff_fold0/EfficientPhys_best.pth"),
             "VIRENet": ("pedrr_kfold_virenet", "VIRENet/VIRENet_fold0/VIRENet_best.pth")}
PF_CKPT = ROOT / "outputs" / "paper_runs" / "pedrr_kfold_physformer" / "fold0" / "physformer_fold0.pt"
ROWS, NOTES = [], []


def n_params_model(m) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def n_params_state(sd) -> int:
    return int(sum(v.numel() for k, v in sd.items()
                   if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))))


def timeit(fn, device: str, warm: int, rep: int):
    import torch
    with torch.no_grad():
        for _ in range(warm):
            fn()
        if device == "cuda":
            torch.cuda.synchronize()
        ts = []
        for _ in range(rep):
            t = time.perf_counter(); fn()
            if device == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1000.0)
    q = np.percentile(ts, [25, 50, 75])
    return {"median_ms": float(q[1]), "q1_ms": float(q[0]), "q3_ms": float(q[2]), "n_rep": rep}


def flops(fn) -> float:
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn()
    return float(fc.get_total_flops())


def add(component, group, params=None, gflops=None, gpu=None, cpu=None, note=""):
    r = {"component": component, "group": group, "params": params,
         "gflops_per_recording": gflops}
    for dev, t in (("gpu", gpu), ("cpu", cpu)):
        for k in ("median_ms", "q1_ms", "q3_ms", "n_rep"):
            r[f"{dev}_{k}"] = (t or {}).get(k)
    r["note"] = note
    ROWS.append(r)
    print(f"[runtime] {component}: params {params}, GFLOPs {gflops}, GPU {(gpu or {}).get('median_ms')}, "
          f"CPU {(cpu or {}).get('median_ms')} ms", flush=True)


def guarded(name):
    def deco(f):
        def w(*a, **k):
            try:
                return f(*a, **k)
            except Exception as ex:                                  # recorded, never silently dropped
                NOTES.append({"component": name, "error": f"{type(ex).__name__}: {ex}"[:400],
                              "traceback": traceback.format_exc()[-1500:]})
                print(f"[runtime] {name} FAILED: {ex}", flush=True)
        return w
    return deco


# --------------------------------------------------------------------------------------------- helpers
class InAIR:
    """Run inside the vendored AIR-400 code base, as the study did (its relative config paths need cwd = AIR)."""
    def __enter__(self):
        sys.path.insert(0, str(AIR)); self.cwd = os.getcwd(); os.chdir(AIR)
        import processors.pre_processor as _pp
        _pp.cpu_count = lambda: int(os.environ["PEDRR_FLOW_WORKERS"])
        return self

    def __exit__(self, *a):
        os.chdir(self.cwd)


def first_videos():
    man = json.loads(C.COMBINED_MANIFEST.read_text(encoding="utf-8"))
    return sorted(man, key=lambda e: e["subject_id"])[:N_VIDEOS]


def free_mem():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ram_ok(need_gb: float, what: str) -> bool:
    f = C.free_ram_gb()
    if f < need_gb:
        NOTES.append({"component": what, "error": f"CPU timing skipped: {f:.1f} GB host RAM free (< {need_gb})"})
        print(f"[runtime] {what}: CPU timing skipped, {f:.1f} GB host RAM free", flush=True)
        return False
    return True


def cpu_name() -> str:
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        return platform.processor()


# --------------------------------------------------------------------------------------------- A
@guarded("front end")
def front_end():
    """Times the front end on N_VIDEOS recordings; returns the first recording's chunks (8, 180, 6, 96, 96)."""
    with InAIR():
        import processors.pre_processor as _pp
        import dataloaders.inference_dataset as _ids
        import rv2_external_air as A8
        T = {}

        def timed(cls, name, key):
            f = getattr(cls, name)

            def w(self, *a, **k):
                t = time.perf_counter(); r = f(self, *a, **k); T[key] = T.get(key, 0.0) + time.perf_counter() - t
                return r
            setattr(cls, name, w)
        timed(_pp.PreProcessor, "_init_detector", "detector_load")
        timed(_pp.PreProcessor, "get_roi_box", "detection")
        timed(_pp.PreProcessor, "run_optical_flow", "optical_flow")
        timed(_ids.InferenceDataset, "_read_video", "decode")
        per, data = [], None
        for e in first_videos():
            T.clear(); rt = Path(tempfile.mkdtemp(prefix="rv2rt_"))
            t = time.perf_counter()
            ds = _ids.InferenceDataset(A8.make_config(e["full_path"], rt), e["full_path"])
            total = time.perf_counter() - t
            shutil.rmtree(rt, ignore_errors=True)
            rec = {"subject_id": e["subject_id"], "fps": float(ds.fs), "n_chunks": len(ds), "total_s": total,
                   **{f"{k}_s": v for k, v in T.items()}}
            rec["other_s"] = total - sum(T.get(k, 0.0) for k in ("detector_load", "detection", "optical_flow", "decode"))
            per.append(rec); print(f"[runtime] front end {e['subject_id']}: {rec}", flush=True)
            if data is None:
                data = np.stack([ds[i][0] for i in range(len(ds))])[:8].astype(np.float32)
            del ds
        C.write_new_csv(OUTD / "front_end_per_video.csv", pd.DataFrame(per))
    return data


def front_end_rows(P: pd.DataFrame):
    for key, lab in (("decode", "Video decoding and resizing"), ("detection", "Body detection, YOLOv8m (every 10th frame)"),
                     ("optical_flow", "Coarse-to-fine optical flow (CPU, 4 processes)"),
                     ("other", "Cropping, normalisation and chunking"), ("total", "Front end, total")):
        v = P[f"{key}_s"].to_numpy(float) * 1000
        q = np.percentile(v, [25, 50, 75])
        add(lab, "front end", cpu={"median_ms": float(q[1]), "q1_ms": float(q[0]), "q3_ms": float(q[2]), "n_rep": len(v)},
            note=f"{len(v)} recordings, each once; detection on the GPU" if key == "detection" else f"{len(v)} recordings, each once")


@guarded("YOLOv8m size")
def yolo_params():
    from ultralytics import YOLO
    p = n_params_model(YOLO(str(ROOT / "data" / "yolov8m.pt")).model)
    for r in ROWS:
        if r["component"].startswith("Body detection"):
            r["params"] = p


# --------------------------------------------------------------------------------------------- B + E
VIDEO_NETS = ("extractor", "DeepPhys", "TSCAN", "EfficientPhys", "VIRENet", "PhysFormer")
NETD = OUTD / "networks"


def video_network_one(key: str):
    """One video network in its own process: one 180-frame chunk per forward, eight forwards per recording; CPU timing
    and FLOPs first, before any CUDA context exists, then the GPU. (All eight chunks in one forward exceed 16 GB of GPU
    memory for DeepPhys and TS-CAN, and one process timing every network on the CPU exhausted host memory.)"""
    import torch
    try:
        with InAIR():
            if key == "PhysFormer":                      # rPPG-Toolbox, 180-frame chunks at 128 x 128 as trained
                sys.path.insert(0, str(RPPG))
                from neural_methods.model.PhysFormer import ViT_ST_ST_Compact3_TDC_gra_sharp
                m = ViT_ST_ST_Compact3_TDC_gra_sharp(image_size=(180, 128, 128), patches=(4, 4, 4), dim=96, ff_dim=144,
                                                     num_heads=4, num_layers=12, dropout_rate=0.1, theta=0.7)
                m.load_state_dict(torch.load(PF_CKPT, map_location="cpu"), strict=True); m.eval()
                xc = [torch.randn(1, 3, 180, 128, 128, generator=torch.Generator().manual_seed(c)) for c in range(8)]
                fwd = lambda xs: [m(x, 2.0) for x in xs]                                         # noqa: E731
                label, group = "PhysFormer", "published method"
                note = "fold-0 weights used in the paper; 8 chunks x 180 frames at 128 x 128 (as trained), one chunk per forward"
                cw, cr, gw, gr = 1, 3, 3, 20
            else:
                from infer import build_model
                import rv2_external_air as A8
                logger = logging.getLogger("rv2_runtime"); logger.setLevel(logging.ERROR)
                name = "EfficientPhys" if key == "extractor" else key
                cfg = A8.make_config(first_videos()[0]["full_path"], OUTD); cfg["MODEL"]["NAME"] = name
                if key == "extractor":
                    path = A8.extractor_checkpoints(type("a", (), {"ckpt": None})())[0][0]
                    label, group, note = ("Flow-waveform extractor, EfficientPhys motion branch", "RespSalience pipeline",
                                          "registered outer-fold-0 final-epoch weights")
                else:
                    tag, rel = PUBLISHED[key]
                    path = ROOT / "outputs" / "paper_runs" / tag / "fold0" / "run" / "model" / rel
                    label, group, note = {"TSCAN": "TS-CAN"}.get(key, key), "published method", "fold-0 weights used in the paper"
                note += "; 8 chunks x 180 frames at 96 x 96, one chunk per forward"
                sd = torch.load(path, map_location="cpu"); sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
                m = build_model(cfg, logger); m.load_state_dict(sd, strict=True); m.eval()
                X = torch.from_numpy(np.load(NETD / "chunks.npy")); xc = []
                for c in range(X.shape[0]):
                    x = X[c]
                    if name.lower() not in ("deepphys", "tscan"):
                        x = x[:, :3]
                    x = x[: (x.shape[0] // 10) * 10]
                    if name.lower().startswith("efficientphys"):
                        x = torch.cat((x, x[-1:]), 0)
                    xc.append(x.contiguous())
                del X
                fwd = lambda xs: [m(x) for x in xs]                                              # noqa: E731
                cw, cr, gw, gr = CPU_WARM, CPU_REP, GPU_WARM, GPU_REP
            p = n_params_model(m); tc = fl = None
            if ram_ok(MIN_RAM_CPU, label):
                tc = timeit(lambda: fwd(xc), "cpu", cw, cr); fl = flops(lambda: fwd(xc)) / 1e9
            free_mem()
            m.to("cuda"); xg = [x.to("cuda") for x in xc]
            tg = timeit(lambda: fwd(xg), "cuda", gw, gr)
            add(label, group, p, fl, tg, tc, note=note)
    except Exception as ex:
        NOTES.append({"component": key, "error": f"{type(ex).__name__}: {ex}"[:400], "traceback": traceback.format_exc()[-1500:]})
        print(f"[runtime] {key} FAILED: {ex}", flush=True)
    C.write_new_json(NETD / f"{key}.json", {"rows": ROWS, "failures": NOTES, "script_sha256": C.sha256_file(Path(__file__))})


def video_networks(data: np.ndarray):
    import subprocess
    NETD.mkdir(parents=True, exist_ok=True)
    np.save(NETD / "chunks.npy", data)
    for key in VIDEO_NETS:
        out = NETD / f"{key}.json"
        if out.exists():
            C.stop(f"{out} exists; move it aside first")
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--part", "one", "--only", key], cwd=str(ROOT))
        if out.is_file():
            d = json.loads(out.read_text(encoding="utf-8")); ROWS.extend(d["rows"]); NOTES.extend(d["failures"])
        else:
            NOTES.append({"component": key, "error": f"child process exited with code {r.returncode} and wrote no result"})
            print(f"[runtime] {key}: child process exited with code {r.returncode}, no result", flush=True)
    (NETD / "chunks.npy").unlink()


# --------------------------------------------------------------------------------------------- C
@guarded("RespSalience")
def respsalience():
    import torch
    import train_resp_salience_ssl as RS
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort); coh = cohort.set_index("subject_id")
    s = sorted(outer[0]["test"])[0]
    z = np.load(C.OUTER_SIG_ROOT / "fold0" / C.signal_name(s, coh.at[s, "video_id"]), allow_pickle=False)
    x_np = RS.prep(np.asarray(z["flow"], float))[None, None]
    bins = torch.tensor(RS.BINS)
    models = []
    for seed in range(6):
        ck = torch.load(C.OUT / "models" / "primary" / "outer0" / f"seed{seed}" / "resp_salience_final.pt", map_location="cpu")
        e, h = RS.Encoder(), RS.SalHead()
        e.load_state_dict(ck["encoder_state_dict"]); h.load_state_dict(ck["head_state_dict"])
        models.append((e.eval(), h.eval()))
    per_seed = n_params_model(models[0][0]) + n_params_model(models[0][1])

    def run(dev, k):
        x = torch.tensor(x_np, device=dev); b = bins.to(dev)
        ms = [(e.to(dev), h.to(dev)) for e, h in models[:k]]

        def f():
            out = []
            for e, h in ms:
                sal = h(e(x)); sn = sal / (sal.sum(1, keepdim=True) + 1e-8)
                out.append(((sn * b).sum(1), sn[:, b >= 50.0].sum(1)))
            return out
        return f
    for k, lab in ((1, "RespSalience, one seed"), (6, "RespSalience, six-seed ensemble (as reported)")):
        tg = timeit(run("cuda", k), "cuda", GPU_WARM, GPU_REP)
        fc = run("cpu", k); tc = timeit(fc, "cpu", CPU_WARM, max(CPU_REP, 50)); fl = flops(fc)
        add(lab, "RespSalience pipeline", per_seed * k, fl / 1e9, tg, tc, note="registered outer-fold-0 weights; 1,440-sample input; rate and threshold mass")


# --------------------------------------------------------------------------------------------- D
@guarded("PRISM-Breath")
def prism():
    import torch
    from torch.utils.data import DataLoader
    sys.path.insert(0, str(ROOT))
    from src.core.respiratory_benchmark_dataset import RespiratoryBenchmarkDataset
    from src.core.prism_breath_model import build_prism_breath_model_from_config
    ck = torch.load(C.OUT / "prism_clean" / "fold0" / "run" / "prism_breath_best.pt", map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}); mc = cfg.get("model_config", cfg)
    m = build_prism_breath_model_from_config(mc)
    missing, unexpected = m.load_state_dict(ck["state_dict"], strict=False)
    m.eval()
    ds = RespiratoryBenchmarkDataset(signal_dir=str(C.OUTER_SIG_ROOT / "fold0"), manifest_path=str(C.KF / "fold0" / "test.json"),
                                     seq_len=int(mc.get("seq_len", cfg.get("seq_len", 300))))
    batch = next(iter(DataLoader(ds, batch_size=1, shuffle=False)))

    def run(dev):
        mm = m.to(dev)
        kw = {k: batch[k2].to(dev) for k, k2 in (("depth", "depth"), ("flow", "flow"), ("audio", "audio"),
                                                 ("age_months", "age_months"), ("modality_mask", "modality_mask"),
                                                 ("dataset_ids", "dataset_id"))}
        return lambda: mm(**kw)
    tg = timeit(run("cuda"), "cuda", GPU_WARM, GPU_REP)
    fc = run("cpu"); tc = timeit(fc, "cpu", CPU_WARM, max(CPU_REP, 50)); fl = flops(fc)
    add("PRISM-Breath, one seed (as reported)", "comparator", n_params_model(m), fl / 1e9, tg, tc,
        note=f"registered outer-fold-0 checkpoint; 300-sample flow and intensity inputs plus the zero audio branch; "
             f"load_state_dict missing {len(missing)}, unexpected {len(unexpected)}")


def start_watchdog():
    """Protect the workstation: end this process before host memory runs out."""
    import threading

    def run():
        while True:
            f = C.free_ram_gb()
            if f < RAM_KILL_GB:
                print(f"[runtime] WATCHDOG: {f:.2f} GB host RAM free; exiting", flush=True)
                os._exit(3)
            time.sleep(0.25)
    threading.Thread(target=run, daemon=True).start()


def main() -> int:
    import argparse
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("all", "networks", "one"), default="all",
                    help="networks: reuse front_end_per_video.csv from an earlier full run and time every network again; "
                         "one: internal, a single video network (--only) in a child process")
    ap.add_argument("--only", choices=VIDEO_NETS)
    a = ap.parse_args()
    if a.part == "one":
        start_watchdog()
        video_network_one(a.only)
        return 0
    if a.part == "all":
        if OUTD.exists() and any(OUTD.iterdir()):
            C.stop(f"{OUTD} already holds results; move them aside first")
        OUTD.mkdir(parents=True, exist_ok=True)
    else:
        if not (OUTD / "front_end_per_video.csv").is_file():
            C.stop("--part networks needs front_end_per_video.csv from an earlier full run")
        for f in ("runtime_profile.csv", "runtime_env.json"):
            if (OUTD / f).exists():
                C.stop(f"{OUTD / f} exists; move it aside first")
    if C.free_ram_gb() < MIN_RAM_START:
        C.stop(f"only {C.free_ram_gb():.1f} GB host RAM free (need {MIN_RAM_START})")
    torch.backends.cudnn.benchmark = False

    start_watchdog()
    t0 = time.time()
    if a.part == "all":
        data = front_end()
        src = "the first recording's eight chunks"
    else:
        data = np.random.default_rng(0).standard_normal((8, 180, 6, 96, 96)).astype(np.float32)
        src = ("seeded standard-normal tensor of the recording's shape (8 x 180 x 6 x 96 x 96); timing and FLOPs of these "
               "networks do not depend on input values")
    front_end_rows(pd.read_csv(OUTD / "front_end_per_video.csv"))
    if data is not None:
        video_networks(data); del data
    free_mem(); respsalience(); free_mem(); prism(); free_mem(); yolo_params()
    env = {"part": a.part, "video_network_input": src, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "cpu": cpu_name(), "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "python": sys.version.split()[0],
           "flow_workers": int(os.environ["PEDRR_FLOW_WORKERS"]), "script_sha256": C.sha256_file(Path(__file__)),
           "git": C.git_info()["commit"], "finished_utc": C.now_utc(), "minutes": round((time.time() - t0) / 60, 1),
           "failures": NOTES}
    C.write_new_csv(OUTD / "runtime_profile.csv", pd.DataFrame(ROWS))
    C.write_new_json(OUTD / "runtime_env.json", env)
    print(f"[runtime] done in {env['minutes']} min; {len(NOTES)} failure(s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
