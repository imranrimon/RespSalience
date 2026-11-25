"""Fig. 1 (version 2): one chest-region frame per WHO age band from Pediatric-RR-332 (single column).

Selection rule, fixed before looking at any model output: in each age band, the child whose age is closest to the
band's median age, ties broken in subject-ID order; the first such child whose frame shows the chest and abdomen was
used, and for all three bands that was the first candidate. The frame is the middle frame of the video. The crop
keeps x in [0.156, 0.885] and y in [0.18, 0.78] of the frame, the same for every child: it removes the burned-in clip
identifier at the lower left for both recording resolutions (1280x720 and 1920x1080) and keeps the top edge of the
frame, where a cheek or the edge of the face can appear, out of the figure. The released
videos exclude faces; source: Khan et al., Mendeley Data v2, doi 10.17632/72dd3rkttf.2, CC BY 4.0.

    python scripts/make_fig1_dataset_v2.py --check           # writes outputs/manuscript_update/figs_v2/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

import figstyle as S
from make_fig_pipeline_overview import video_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "rerun_v2"))
import rv2_common as C  # noqa: E402

OUT = ROOT / "outputs" / "manuscript_update" / "figs_v2"
CROP = (0.156, 0.18, 0.885, 0.78)             # x0, y0, x1, y1 as fractions of the frame
BANDS = (("<2mo", "Under 2 months"), ("2-12mo", "2 to 12 months"), ("12-60mo", "12 to 60 months"))


def pick(cohort, band):
    s = cohort[cohort.age_band == band].copy()
    s["d"] = (s.age_months - s.age_months.median()).abs()
    r = s.sort_values(["d", "subject_id"]).iloc[0]
    return r.subject_id, r.video_id, int(r.age_months)


def middle_frame(path, width_px=900):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read the middle frame of {path}")
    h, w = fr.shape[:2]
    x0, y0, x1, y1 = (int(round(CROP[0] * w)), int(round(CROP[1] * h)), int(round(CROP[2] * w)), int(round(CROP[3] * h)))
    fr = fr[y0:y1, x0:x1]
    fr = cv2.resize(fr, (width_px, int(round(width_px * fr.shape[0] / fr.shape[1]))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, (w, h)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--name", default="Fig1_dataset_v2")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    S.setup()
    cohort = C.load_cohort()
    c = S.Canvas(3.5, 100.0, 24.0)
    w, gap = 31.4, 2.4
    x = (100.0 - 3 * w - 2 * gap) / 2
    for band, label in BANDS:
        sid, vid, age = pick(cohort, band)
        img, (W, H) = middle_frame(video_path(sid, vid))
        h = w * img.shape[0] / img.shape[1]
        y = 5.4
        c.image(img, x, y, w, h)
        c.text(x + w / 2, y + h + 2.3, label, size=S.FS_LAB)
        c.text(x + w / 2, y - 2.4, f"{age} month{'s' if age != 1 else ''}", size=S.FS_SMALL, color=S.GREY_D)
        print(f"{band}: {sid} ({vid}), age {age} months, source {W}x{H}")
        x += w + gap
    if a.check:
        c.check()
    for p in c.save(Path(a.out_dir), a.name):
        print("wrote", p)


if __name__ == "__main__":
    main()
