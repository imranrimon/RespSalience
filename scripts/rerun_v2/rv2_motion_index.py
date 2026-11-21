"""Addendum A2.2 motion features (scripts/rerun_v2/analysis_protocol_addendum_A2.yaml). Label-free, model-free.

For each of the 332 clips, reads the 8 frozen extractor input chunks, takes channel 2 (coarse2fine optical-flow
magnitude in the infant ROI resized to 96 x 96; verified = sqrt(ch0^2 + ch1^2)), forms the per-frame ROI-mean
magnitude m(t) over the 1440 frames the extractor reads, and writes:
    motion_burst_fraction = mean(m > 3 x median(m))   (primary)
    motion_energy         = median(m), px/frame       (secondary)
    motion_mean, motion_p95                          (context only)
Chunk sizes are checked against the frozen P0 cache inventory. Nothing is fitted.

    python scripts/rerun_v2/rv2_motion_index.py          # -> outputs/rerun_cleanouter_v2/addendum_A2/motion_index.csv
    python scripts/rerun_v2/rv2_motion_index.py --limit 3 --out <scratch dir>     (testing only)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rv2_common as C  # noqa: E402

FLOW_MAG_CHANNEL = 2
FRAMES_PER_CHUNK = 180
BURST_FACTOR = 3.0
MIN_FREE_RAM_GB = 1.0


def frame_means(idx: str, inv: pd.DataFrame) -> np.ndarray:
    parts = []
    for i in range(C.CHUNKS_PER_CLIP):
        f = C.CACHE_SUB / f"{idx}_input_{i:03d}.npy"
        if not f.is_file():
            C.stop(f"{f.name}: missing")
        if f.name not in inv.index or int(inv.at[f.name, "size_bytes"]) != f.stat().st_size:
            C.stop(f"{f.name}: size differs from the frozen cache inventory")
        a = np.load(f, mmap_mode="r")
        if a.ndim != 4 or a.shape[0] != FRAMES_PER_CHUNK or a.shape[-1] != 6:
            C.stop(f"{f.name}: unexpected shape {a.shape}")
        mag = np.asarray(a[..., FLOW_MAG_CHANNEL], dtype=np.float64)
        if not np.all(np.isfinite(mag)) or (mag < 0).any():
            C.stop(f"{f.name}: flow magnitude not finite and non-negative")
        parts.append(mag.reshape(FRAMES_PER_CHUNK, -1).mean(1))
        del a, mag
    m = np.concatenate(parts)
    if m.shape != (C.SIGNAL_LEN,):
        C.stop(f"{idx}: expected {C.SIGNAL_LEN} frames, got {m.shape}")
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT / "addendum_A2"))
    ap.add_argument("--limit", type=int, default=0, help="first N children only (testing; never for real outputs)")
    a = ap.parse_args()
    out = Path(a.out)
    if a.limit and out.resolve() == (C.OUT / "addendum_A2").resolve():
        C.stop("--limit is for testing and may not write the real output")
    if (out / "motion_index.csv").exists():
        print(f"[skip] {out / 'motion_index.csv'} exists", flush=True)
        return 0
    inv = pd.read_csv(C.OUT / "inventory" / "cache_files.csv").set_index("file")
    cohort = C.load_cohort().sort_values("subject_id").reset_index(drop=True)
    if a.limit:
        cohort = cohort.head(a.limit)
    rows, t0 = [], time.time()
    for n, r in enumerate(cohort.itertuples(), 1):
        if C.free_ram_gb() < MIN_FREE_RAM_GB:
            C.stop(f"free RAM below {MIN_FREE_RAM_GB} GB; stopped before {r.subject_id} (rerun later; nothing written)")
        m = frame_means(f"{r.subject_id}_{r.video_id}", inv)
        med = float(np.median(m))
        rows.append({"subject_id": r.subject_id, "video_id": r.video_id, "n_frames": len(m),
                     "motion_burst_fraction": float(np.mean(m > BURST_FACTOR * med)), "motion_energy": med,
                     "motion_mean": float(m.mean()), "motion_p95": float(np.percentile(m, 95))})
        if n % 25 == 0:
            print(f"{n}/{len(cohort)} clips, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    C.write_new_csv(out / "motion_index.csv", df)
    C.write_new_json(out / "motion_index_DONE.json", {
        "n_children": len(df), "limit": a.limit, "cache_dir": str(C.CACHE_SUB.relative_to(C.ROOT)),
        "cache_inventory_sha256": C.sha256_file(C.OUT / "inventory" / "cache_files.csv"),
        "flow_magnitude_channel": FLOW_MAG_CHANNEL, "burst_factor": BURST_FACTOR,
        "motion_index_sha256": C.sha256_file(out / "motion_index.csv"), "seconds": round(time.time() - t0, 1),
        "finished_utc": C.now_utc(), "script_sha256": C.sha256_file(Path(__file__)), "git_head": C.git_info()["commit"]})
    print(f"wrote {out / 'motion_index.csv'} ({len(df)} children, {time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
