"""Verify what PRISM-Breath's second input channel is (supplement, Section S2-D).

The signal files call PRISM-Breath's second channel "depth". It is not a depth estimate. It is the mean
grey level of a fixed central image region (rows 10-95%, columns 15-85% of a 160 x 90 greyscale frame),
band-passed to 0.20-1.30 Hz by zeroing Fourier components outside that band. The extractor is
src/core/respiratory_signal_extractor.py, variant "gated_consensus". It writes a constant zero for audio
and calls no depth model.

The script runs the checks reported in the supplement:
  1. re-extraction (optional, --reextract, about 5 s per video): re-running the extractor on the
     original videos reproduces the stored channel exactly;
  2. spectral signature: all of the stored channel's energy lies between 0.20 and 1.30 Hz (25 Hz video).
     Zeroing Fourier components gives a share of 1 up to float32 rounding; on white noise, a zero-phase
     Butterworth band-pass of order 2 to 8 over the same band leaves 92-97% of the energy in it. The same
     test runs on the earlier smaller-region variant and on the AIR-125/AIR-400 clips of the earlier
     version's runs, at each clip's frame rate (read from air_signals_learned when a file stores none);
  3. identity: the channel is the same, child by child, in the inputs of the earlier main PRISM-Breath
     runs and in the five outer folds of the rerun;
  4. audio: the audio channel is exactly zero in every copy.

Run from the repository root (the data/ directory is not distributed):
    python scripts/verify_prism_intensity_channel.py                       # checks 2-4, about a minute
    python scripts/verify_prism_intensity_channel.py --reextract           # adds check 1, about 30 min
    python scripts/verify_prism_intensity_channel.py --reextract --limit 3 # quick re-extraction test
Exit status 0 means every check passed.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"

BAND_HZ = (0.20, 1.30)
PEDRR_FPS = 25.0
FRACTION_TOL = 1e-9          # float32 storage leaves out-of-band energy near 1e-14 of the total
MANIFEST = DATA / "organized" / "journal_lodo_pediatric-rr_test.json"
STORED = DATA / "pedrr_signals_v3"   # the rerun copies its intensity and audio channels from here
COPIES = [DATA / "pedrr_signals_learned"] + [
    DATA / "pedrr_signals_learned_outerfold" / f"fold{k}" for k in range(5)]
EARLIER_VARIANT = DATA / "pedrr_signals_v2"
AIR_WITH_FPS = DATA / "air_signals_learned"
AIR_SETS = [AIR_WITH_FPS, DATA / "air_signals_learned_nofps", DATA / "air_signals_v2"]


def rel(p):
    return Path(p).relative_to(ROOT).as_posix()


def energy(x, fps):
    x = np.asarray(x, np.float64)
    e = np.abs(np.fft.rfft(x - x.mean())) ** 2
    e[0] = 0.0
    return e, np.fft.rfftfreq(len(x), 1.0 / fps)


def in_band_fraction(x, fps):
    e, f = energy(x, fps)
    tot = e.sum()
    return float(e[(f >= BAND_HZ[0]) & (f <= BAND_HZ[1])].sum() / tot) if tot > 0 else float("nan")


def load_items(manifest):
    items = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if isinstance(items, dict):
        items = items.get("samples") or items.get("items") or items.get("videos") or []
    return [it for it in items if it.get("dataset") == "Pediatric-RR"]


def stem(it):
    return f"Pediatric-RR_{it['subject_id']}_{it['video_id']}.npz"


def report(name, passed, detail):
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    return passed


def main():
    ap = argparse.ArgumentParser(description="Verify PRISM-Breath's intensity channel (supplement S2-D).")
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--reextract", action="store_true", help="re-run the extractor on the original videos")
    ap.add_argument("--limit", type=int, default=None, help="re-extract only the first N children")
    ap.add_argument("--skip-air", action="store_true", help="skip the AIR-125/AIR-400 spectral check")
    ap.add_argument("--csv", default=None, help="write per-child re-extraction results to this CSV")
    a = ap.parse_args()

    items = load_items(a.manifest)
    ok = report("children in manifest", len(items) > 0, f"{len(items)} Pediatric-RR children")

    # 2 and 4 on the stored channel; 3 and 4 on every copy
    frac, audio_max = [], 0.0
    same = {rel(d): 0 for d in COPIES}
    for it in items:
        z = np.load(STORED / stem(it), allow_pickle=True)
        x = z["depth"]
        frac.append(in_band_fraction(x, PEDRR_FPS))
        audio_max = max(audio_max, float(np.abs(z["audio"]).max()))
        for d in COPIES:
            p = d / stem(it)
            if p.exists():
                c = np.load(p, allow_pickle=True)
                same[rel(d)] += int(np.array_equal(c["depth"], x))
                audio_max = max(audio_max, float(np.abs(c["audio"]).max()))
    frac = np.array(frac)
    ok &= report("spectral signature (stored channel)", bool(np.all(frac >= 1 - FRACTION_TOL)),
                 f"{int((frac >= 1 - FRACTION_TOL).sum())}/{len(frac)} children with all energy in "
                 f"{BAND_HZ[0]:.2f}-{BAND_HZ[1]:.2f} Hz at {PEDRR_FPS:g} Hz; smallest share {frac.min():.9f}")
    for d, n in same.items():
        ok &= report(f"identity with {d}", n == len(items), f"{n}/{len(items)} children identical")
    ok &= report("audio channel", audio_max == 0.0, f"largest |audio| over all copies {audio_max:g}")

    # 2 on the earlier smaller-region variant
    if EARLIER_VARIANT.exists():
        fr, am = [], 0.0
        for it in items:
            z = np.load(EARLIER_VARIANT / stem(it), allow_pickle=True)
            fr.append(in_band_fraction(z["depth"], PEDRR_FPS))
            am = max(am, float(np.abs(z["audio"]).max()))
        fr = np.array(fr)
        ok &= report(f"spectral signature ({rel(EARLIER_VARIANT)})", bool(np.all(fr >= 1 - FRACTION_TOL)) and am == 0.0,
                     f"{int((fr >= 1 - FRACTION_TOL).sum())}/{len(fr)} in band; largest |audio| {am:g}")

    # 2 on the AIR clips of the earlier version's runs, at each clip's frame rate
    if not a.skip_air and AIR_WITH_FPS.exists():
        fps_of = {p.name: float(np.load(p, allow_pickle=True)["fps"]) for p in sorted(AIR_WITH_FPS.glob("*.npz"))}
        for d in AIR_SETS:
            if not d.exists():
                print(f"[SKIP] {rel(d)}: not found")
                continue
            fr, am, no_rate = [], 0.0, 0
            for p in sorted(d.glob("*.npz")):
                z = np.load(p, allow_pickle=True)
                fps = float(z["fps"]) if "fps" in z.files else fps_of.get(p.name)
                am = max(am, float(np.abs(z["audio"]).max()))
                if fps is None:
                    no_rate += 1
                    continue
                fr.append(in_band_fraction(z["depth"], fps))
            fr = np.array(fr)
            ok &= report(f"spectral signature ({rel(d)})",
                         len(fr) > 0 and bool(np.all(fr >= 1 - FRACTION_TOL)) and am == 0.0 and no_rate == 0,
                         f"{int((fr >= 1 - FRACTION_TOL).sum())}/{len(fr) + no_rate} clips with all energy in "
                         f"{BAND_HZ[0]:.2f}-{BAND_HZ[1]:.2f} Hz at the clip's frame rate; "
                         f"smallest share {fr.min() if len(fr) else float('nan'):.9f}; largest |audio| {am:g}")

    # 1: re-extraction from the original videos
    if a.reextract:
        from src.core.respiratory_signal_extractor import extract_video_signals
        todo = items[: a.limit] if a.limit else items
        rows, t0 = [], time.time()
        for i, it in enumerate(todo):
            stored = np.load(STORED / stem(it), allow_pickle=True)["depth"].astype(np.float64)
            r = extract_video_signals(str(DATA / it["relative_path"].replace("\\", "/")), variant="gated_consensus")
            if r is None:
                rows.append([it["subject_id"], it["video_id"], "", len(stored), "unreadable"])
                continue
            new = np.asarray(r["depth"], np.float64)
            dmax = float(np.abs(new - stored).max()) if len(new) == len(stored) else float("nan")
            rows.append([it["subject_id"], it["video_id"], len(new), len(stored), dmax])
            if (i + 1) % 50 == 0:
                print(f"  re-extracted {i + 1}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
        if a.csv:
            with open(a.csv, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["subject_id", "video_id", "len_new", "len_stored", "max_abs_diff"])
                w.writerows(rows)
        exact = sum(1 for r in rows if isinstance(r[4], float) and r[4] == 0.0)
        ok &= report("re-extraction from the original videos", exact == len(todo),
                     f"{exact}/{len(todo)} children reproduced exactly (max |difference| 0)")

    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
