"""Addendum A4 pretraining data: thoracic-belt windows with automatic rate labels from the 70 local NCHSDB nights.

Source: data/nchsdb/Sleep_Data/*.edf (PhysioNet nch-sleep 3.1.0, infant polysomnography; ages from
outputs/nchsdb_cohort.csv). No Pediatric-RR data is read, so pretraining cannot leak into the rerun evaluation.

Per night: the thoracic belt (label containing 'thor' or 'chest': 55 nights say "Resp Thoracic", 15 "Resp Chest") and the
abdominal belt (label containing 'abd'), exactly one each, else the night is skipped and logged;
digital -> physical scaling; resampled to 25 Hz (scipy resample_poly); cut into non-overlapping 2880-sample
(115.2 s) windows. Artifact gate per window: non-zero SD, and at most 10% of 2-s blocks with SD below 1% of the
window's median block SD (flat-lines / disconnections).
Labels for each time-compression factor f in {1.0, 1.25, 1.5, 1.75, 2.0} (pretraining augmentation that extends
sleeping-infant rates into the tachypnea range): raw segment = first round(1440 f) samples of each belt; Welch PSD
(fs 25, nperseg min(1024, n), Hann, 50% overlap, linear detrend) peak in 0.10-1.70 Hz -> RR_thor, RR_abd;
SNR = peak / median in-band power. Valid iff |RR_thor - RR_abd| <= 3 bpm and SNR_thor >= 5; label_f =
f x mean(RR_thor, RR_abd), valid only if 6 <= label_f <= 88 bpm (inside the 6-90 bpm salience grid).

    python scripts/rerun_v2/rv2_nchsdb_windows.py              # -> outputs/rerun_cleanouter_v2/addendum_A4/nchsdb_windows.*
    python scripts/rerun_v2/rv2_nchsdb_windows.py --limit 1 --out <scratch dir>     (testing only)
"""
from __future__ import annotations

import argparse
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as ss

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rv2_common as C  # noqa: E402

EDF_DIR = C.ROOT / "data" / "nchsdb" / "Sleep_Data"
COHORT_CSV = C.ROOT / "outputs" / "nchsdb_cohort.csv"
FS = 25
WIN = 2880
FACTORS = (1.0, 1.25, 1.5, 1.75, 2.0)
AGREE_BPM, MIN_SNR, LABEL_MIN, LABEL_MAX = 3.0, 5.0, 6.0, 88.0
BAND = (0.10, 1.70)
MIN_FREE_RAM_GB = 1.0


def read_edf_channels(path: Path, want: dict) -> dict:
    """Minimal EDF/EDF+C reader: returns {key: (physical signal float64, fs)} for the channel whose label contains any
    of the `want[key]` substrings (case-insensitive); exactly one match per key is required."""
    with open(path, "rb") as h:
        hdr = h.read(256)
        ns = int(hdr[252:256].decode("latin-1").strip())
        nrec = int(hdr[236:244].decode("latin-1").strip())
        dur = float(hdr[244:252].decode("latin-1").strip())
        reserved = hdr[192:236].decode("latin-1").strip()
        sh = h.read(256 * ns)
    if reserved.startswith("EDF+D"):
        raise ValueError("discontinuous EDF+D")

    def col(o, w):
        return [sh[o * ns + w * i: o * ns + w * (i + 1)].decode("latin-1").strip() for i in range(ns)]
    labels = col(0, 16); pmin = list(map(float, col(104, 8))); pmax = list(map(float, col(112, 8)))
    dmin = list(map(float, col(120, 8))); dmax = list(map(float, col(128, 8))); nsamp = list(map(int, col(216, 8)))
    per_rec = sum(nsamp)
    if nrec <= 0 or path.stat().st_size < 256 * (ns + 1) + 2 * per_rec * nrec:
        raise ValueError("truncated EDF")
    raw = np.memmap(path, dtype="<i2", mode="r", offset=256 * (ns + 1), shape=(nrec, per_rec))
    offs = np.concatenate([[0], np.cumsum(nsamp)])
    out = {}
    for key, sub in want.items():
        idx = [i for i, l in enumerate(labels) if any(s_ in l.lower() for s_ in sub)]
        if len(idx) != 1:
            raise ValueError(f"{len(idx)} channels match '{sub}': {[labels[i] for i in idx]}")
        i = idx[0]
        dig = np.asarray(raw[:, offs[i]:offs[i + 1]], dtype=np.float64).reshape(-1)
        phys = (dig - dmin[i]) * (pmax[i] - pmin[i]) / (dmax[i] - dmin[i]) + pmin[i]
        out[key] = (phys, nsamp[i] / dur)
    del raw
    return out


def to_25hz(x: np.ndarray, fs: float) -> np.ndarray:
    if abs(fs - round(fs)) > 1e-6:
        raise ValueError(f"non-integer sampling rate {fs}")
    fs = int(round(fs)); g = gcd(FS, fs)
    return ss.resample_poly(x, FS // g, fs // g)


def welch_peak(x: np.ndarray):
    f, p = ss.welch(x, fs=FS, nperseg=min(1024, len(x)), window="hann", noverlap=None, detrend="linear")
    band = (f >= BAND[0]) & (f <= BAND[1])
    fb, pb = f[band], p[band]
    j = int(np.argmax(pb)); med = float(np.median(pb))
    return 60.0 * float(fb[j]), (float(pb[j] / med) if med > 0 else np.nan)


def window_ok(w: np.ndarray) -> bool:
    if not np.all(np.isfinite(w)) or float(np.std(w)) <= 0:
        return False
    blocks = w[: (len(w) // (2 * FS)) * 2 * FS].reshape(-1, 2 * FS).std(1)
    med = float(np.median(blocks))
    return med > 0 and float(np.mean(blocks < 0.01 * med)) <= 0.10


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT / "addendum_A4"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    if a.limit and out.resolve() == (C.OUT / "addendum_A4").resolve():
        C.stop("--limit is for testing and may not write the real output")
    if (out / "nchsdb_windows.npz").exists():
        print(f"[skip] {out / 'nchsdb_windows.npz'} exists", flush=True)
        return 0
    coh = pd.read_csv(COHORT_CSV)
    coh["record_id"] = coh["record"].str.replace("Sleep_Data/", "", regex=False).str.replace(".edf", "", regex=False)
    if a.limit:
        coh = coh.head(a.limit)
    X, rows, nights, t0 = [], [], [], time.time()
    for r in coh.itertuples():
        f = EDF_DIR / f"{r.record_id}.edf"
        if C.free_ram_gb() < MIN_FREE_RAM_GB:
            C.stop(f"free RAM below {MIN_FREE_RAM_GB} GB before {r.record_id}; nothing written")
        try:
            ch = read_edf_channels(f, {"thor": ("thor", "chest"), "abd": ("abd",)})
            thor, abd = to_25hz(*ch["thor"]), to_25hz(*ch["abd"])
        except (ValueError, OSError) as e:
            nights.append({"record_id": r.record_id, "status": f"skipped: {e}", "n_windows": 0, "n_labelled": 0}); continue
        n = min(len(thor), len(abd)) // WIN
        nlab = 0
        for wi in range(n):
            wt, wa = thor[wi * WIN:(wi + 1) * WIN], abd[wi * WIN:(wi + 1) * WIN]
            if not (window_ok(wt) and window_ok(wa)):
                continue
            rec = {"record_id": r.record_id, "window": wi, "start_s": wi * WIN / FS, "age_months": float(r.age_months)}
            anyv = False
            for fac in FACTORS:
                m = int(round(1440 * fac))
                rt, snr_t = welch_peak(wt[:m]); ra, snr_a = welch_peak(wa[:m])
                lab = fac * 0.5 * (rt + ra)
                ok = abs(rt - ra) <= AGREE_BPM and snr_t >= MIN_SNR and LABEL_MIN <= lab <= LABEL_MAX
                rec[f"label_f{fac:g}"] = lab if ok else np.nan
                rec[f"rr_thor_f{fac:g}"], rec[f"rr_abd_f{fac:g}"], rec[f"snr_thor_f{fac:g}"] = rt, ra, snr_t
                anyv |= ok
            if anyv:
                X.append(wt.astype(np.float32)); rows.append(rec); nlab += 1
        nights.append({"record_id": r.record_id, "status": "ok", "n_windows": n, "n_labelled": nlab,
                       "age_months": float(r.age_months), "hours": round(len(thor) / FS / 3600, 2)})
        print(f"{r.record_id}: {nlab}/{n} windows labelled ({time.time() - t0:.0f}s)", flush=True)
    if not rows:
        C.stop("no labelled windows")
    meta = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    C.write_new_csv(out / "nchsdb_windows.csv", meta)
    C.write_new_csv(out / "nchsdb_nights.csv", pd.DataFrame(nights))
    np.savez_compressed(out / "nchsdb_windows.npz", X=np.stack(X), record_id=meta["record_id"].astype(str).to_numpy().astype("U32"),
                        window=meta["window"].to_numpy(), fs=np.float32(FS))
    C.write_new_json(out / "nchsdb_windows_DONE.json", {
        "n_windows": len(meta), "n_nights_used": int(sum(1 for n_ in nights if n_["status"] == "ok")),
        "n_nights_skipped": int(sum(1 for n_ in nights if n_["status"] != "ok")), "factors": FACTORS,
        "rule": {"agree_bpm": AGREE_BPM, "min_snr": MIN_SNR, "label_range": [LABEL_MIN, LABEL_MAX], "band_hz": BAND},
        "windows_csv_sha256": C.sha256_file(out / "nchsdb_windows.csv"), "npz_sha256": C.sha256_file(out / "nchsdb_windows.npz"),
        "edf_sha256sums_file": "data/nchsdb/SHA256SUMS.txt", "limit": a.limit, "seconds": round(time.time() - t0, 1),
        "finished_utc": C.now_utc(), "script_sha256": C.sha256_file(Path(__file__)), "git_head": C.git_info()["commit"]})
    print(f"wrote {len(meta)} labelled windows from {len(nights)} nights", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
