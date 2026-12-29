"""Build the Zenodo deposit of the clean-outer rerun (rerun v2) behind the JBHI manuscript.

Writes dist/respsalience-rerun-v2/ with four parts, each also zipped:
  results/              frozen protocol and configurations, addendum protocols and outputs, deviation log,
                        results manifests, per-fold and ensemble predictions (with each child's Pediatric-RR-332
                        labels, CC BY 4.0)
  weights_respsalience/ RespSalience and regressor checkpoints of the registered run and the camera-cohort addenda
  weights_prism/        PRISM-Breath checkpoints (registered 12-s fits, held-out-site fits, addendum A20)
  weights_extractors/   the final-epoch weights of the 28 fold-specific flow extractors that produced every signal

Excluded on purpose: anything derived from the NCH Sleep DataBank (PhysioNet credentialed access; addenda A4, A12,
A17 and the A4-pretrained models) or from ETNA (A14), raw logs, every intermediate extractor epoch, the multi-GB
inner-fold fits of addenda A7, A9 and A10, and every recording or signal. Absolute local and server paths in text
files and in checkpoint metadata are made relative (tensors verified bit-identical); MANIFEST.csv marks each file
so changed and keeps its original SHA-256.

Usage (repository root):  python scripts/build_rerun_bundle.py [--zip] [--server-root /path/of/a/server/copy ...]
Pass --server-root for each server copy of the repository that wrote records (addendum A20's ran on a GPU server);
the build stops if any absolute path survives. From Git Bash, set MSYS_NO_PATHCONV=1 so the argument is not
rewritten into a Windows path.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RV = ROOT / "outputs" / "rerun_cleanouter_v2"
OUT_DEFAULT = ROOT / "dist" / "respsalience-rerun-v2"

EXCLUDED_ADDENDA = {"addendum_A4", "addendum_A12", "addendum_A14", "addendum_A17"}   # NCH / ETNA derived
TEXT_EXT = {".csv", ".json", ".yaml", ".yml", ".md", ".txt", ".sha256"}
SKIP_PARTS = {"gate", "remote", "prism_full", "smoke", "_failed_attempts", "models", "logs", "_superseded_run2_single_process"}
TOP_SKIP_DIRS = {"logs", "inventory", "figures", "models", "extractors", "prism_clean", "prism_clean_seeds", "prism_loso"}
TOP_SKIP_FILES = {"input_inventory.csv", "cache_missing_audit.csv"}            # file-level inventories of the raw data
POSTHOC_SKIP = {"a12_noise_leak_check.csv"}                                     # A12 is NCH-derived
RESP_MODEL_DIRS = ["primary", "reghead", "matched85", "loso", "inner", "repeat", "a7_outer", "a16_speedaug",
                   "a18_window12", "a21_gauss", "a21_grid120", "a21_lds", "a21_reg_w12", "a21_reg_w24",
                   "a21_reg_w36", "a21_reg_w48", "a21_sal_w24", "a21_sal_w36", "a21_sal_w48", "a21_sig1",
                   "a21_sig4", "a22_flowint", "a22_int"]
WEIGHT_KEEP = re.compile(r"(\.pt|\.pth|DONE\.json|predictions(_standard)?\.csv|salience_distributions\.npz|"
                         r"_spec\.json|outer_train_manifest\.json|provenance\.json|extractor_rr_qc\.csv)$")

# Absolute prefixes to remove, built at run time from this machine (repository root, home directory) and from
# --server-root, so no user or machine name is written into this file. Filled by configure_paths().
PATH_SUBS: list = []           # (compiled pattern, replacement), applied in order
CKPT_PATH_MARKS: tuple = ()    # byte strings that mark a checkpoint whose metadata holds an absolute path
LEFTOVER_MARKS: tuple = ()     # strings that must not remain in any bundled text file


def _win_forms(p: str, drive: bool = True) -> list[str]:
    """A Windows path as it appears in files: raw, JSON-escaped once and twice, forward slashes, MSYS form."""
    raw = p if drive else p[2:]
    forms = [raw.replace("\\", "\\\\\\\\"), raw.replace("\\", "\\\\"), raw, raw.replace("\\", "/")]
    if drive and len(p) > 2 and p[1] == ":":
        forms.append("/" + p[0].lower() + p[2:].replace("\\", "/"))
    return forms


def configure_paths(server_roots: list[str]) -> None:
    global PATH_SUBS, CKPT_PATH_MARKS, LEFTOVER_MARKS
    end = r"(?![\w-])"                                   # a bare prefix must end at a path boundary
    subs = []
    root, home = str(ROOT), str(Path.home())
    for f in _win_forms(root):                           # repository root, with its separator, then bare
        sep = "\\\\\\\\" if "\\\\\\\\" in f else "\\\\" if "\\\\" in f else "\\" if "\\" in f else "/"
        subs.append((re.compile(re.escape(f + sep)), ""))
    subs += [(re.compile(re.escape(f) + end), ".") for f in _win_forms(root)]
    for s in server_roots:                               # a copy of the repository on a server
        s = s.rstrip("/")
        subs += [(re.compile(re.escape(s + "/")), ""), (re.compile(re.escape(s) + end), ".")]
        parts = s.split("/")
        if len(parts) > 2 and parts[1] == "home":
            subs.append((re.compile(re.escape("/".join(parts[:3])) + end), "~"))
    subs += [(re.compile(re.escape(f) + end), "~") for f in _win_forms(home) + _win_forms(home, drive=False)]
    PATH_SUBS = subs
    user = Path.home().name
    CKPT_PATH_MARKS = (ROOT.name.encode(), f"Users\\{user}".encode(), f"Users/{user}".encode(), b"/home/")
    LEFTOVER_MARKS = (ROOT.name, f"Users\\{user}", f"Users\\\\{user}", f"Users/{user}", "/home/")


def _scrub(o):
    """Copy of a checkpoint object with PATH_SUBS applied to every string; tensors are returned as they are."""
    if isinstance(o, str):
        for a, b in PATH_SUBS:
            o = a.sub(b, o)
        return o
    if isinstance(o, dict):
        return type(o)((k, _scrub(v)) for k, v in o.items())
    if isinstance(o, (list, tuple)):
        return type(o)(_scrub(v) for v in o)
    return o


def _tensors(o, pre=""):
    import torch
    if isinstance(o, torch.Tensor):
        yield pre, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from _tensors(v, f"{pre}.{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from _tensors(v, f"{pre}[{i}]")


def scrub_checkpoint(src: Path, dst: Path) -> None:
    """Rewrite a checkpoint with relative paths in its metadata and prove every tensor is bit-identical."""
    import torch
    ck = torch.load(src, map_location="cpu", weights_only=False)
    torch.save(_scrub(ck), dst)
    a = dict(_tensors(ck)); b = dict(_tensors(torch.load(dst, map_location="cpu", weights_only=False)))
    if a.keys() != b.keys() or not all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a):
        sys.exit(f"{src}: tensors changed while scrubbing paths")
    raw = dst.read_bytes()
    if any(m in raw for m in CKPT_PATH_MARKS):
        sys.exit(f"{src}: a path survived scrubbing")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Bundle:
    def __init__(self, out: Path):
        self.out, self.rows = out, []

    def add(self, src: Path, rel: str, part: str) -> None:
        dst = self.out / part / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        changed = False
        if src.suffix.lower() in TEXT_EXT:
            text = src.read_text(encoding="utf-8", errors="strict")
            new = text
            for a, b in PATH_SUBS:
                new = a.sub(b, new)
            changed = new != text
            dst.write_text(new, encoding="utf-8", newline="")
        elif src.suffix.lower() in (".pt", ".pth") and any(m in src.read_bytes() for m in CKPT_PATH_MARKS):
            scrub_checkpoint(src, dst)
            changed = True
        else:
            shutil.copy2(src, dst)
        dsha = sha256(dst)
        self.rows.append({"part": part, "path": f"{part}/{rel}", "bytes": dst.stat().st_size, "sha256": dsha,
                          "source": src.relative_to(ROOT).as_posix(), "paths_made_relative": changed,
                          "source_sha256": sha256(src) if changed else dsha})


def under_skip(rel: Path) -> bool:
    return any(p in SKIP_PARTS for p in rel.parts[:-1])


def build_results(B: Bundle) -> None:
    part = "results"
    for f in sorted(RV.iterdir()):
        if f.is_file() and f.suffix.lower() in TEXT_EXT and f.name not in TOP_SKIP_FILES:
            B.add(f, f.name, part)
    for d in ("predictions", "loso_manifests", "paper", "runtime", "posthoc_diagnostics"):
        for f in sorted((RV / d).rglob("*")):
            rel = f.relative_to(RV)
            if f.is_file() and f.suffix.lower() in TEXT_EXT and not under_skip(rel) and f.name not in POSTHOC_SKIP:
                B.add(f, rel.as_posix(), part)
    for a in sorted(RV.glob("addendum_*")):
        if a.name in EXCLUDED_ADDENDA:
            continue
        for f in sorted(a.rglob("*")):
            rel = f.relative_to(RV)
            if (f.is_file() and f.suffix.lower() in TEXT_EXT and not under_skip(rel)
                    and not f.name.endswith(".log") and "driver" not in f.name):
                B.add(f, rel.as_posix(), part)
    for y in sorted((ROOT / "scripts" / "rerun_v2").glob("analysis_protocol_addendum_*.yaml")):
        B.add(y, f"addendum_protocols/{y.name}", part)


def build_weights(B: Bundle) -> None:
    for d in RESP_MODEL_DIRS:
        for f in sorted((RV / "models" / d).rglob("*")):
            if f.is_file() and WEIGHT_KEEP.search(f.name):
                B.add(f, f.relative_to(RV / "models").as_posix(), "weights_respsalience")
    for d in ("prism_clean", "prism_clean_seeds", "prism_loso"):
        for f in sorted((RV / d).rglob("*")):
            if f.is_file() and WEIGHT_KEEP.search(f.name) and "_failed_attempts" not in f.parts:
                B.add(f, f.relative_to(RV).as_posix(), "weights_prism")
    a20 = RV / "addendum_A20" / "prism_full"
    for f in sorted(a20.rglob("*")):
        if f.is_file() and WEIGHT_KEEP.search(f.name) and "_failed_attempts" not in f.parts:
            B.add(f, "a20_prism_full/" + f.relative_to(a20).as_posix(), "weights_prism")
    n_ext = 0
    for e in sorted(p for p in (RV / "extractors").iterdir() if p.is_dir() and not p.name.startswith("_")):
        prov = json.load(open(e / "provenance.json", encoding="utf-8"))
        ck = ROOT / Path(prov["final_epoch_checkpoint"].replace("\\", "/"))
        if sha256(ck) != prov["final_epoch_checkpoint_sha256"]:
            sys.exit(f"extractor {e.name}: final-epoch checkpoint hash does not match its provenance record")
        B.add(ck, f"{e.name}/{ck.name}", "weights_extractors")
        for name in ("provenance.json", "DONE.json", "extractor_rr_qc.csv"):
            if (e / name).is_file():
                B.add(e / name, f"{e.name}/{name}", "weights_extractors")
        n_ext += 1
    if n_ext != 28:
        sys.exit(f"expected 28 extractors, found {n_ext}")


def write_manifest(B: Bundle) -> None:
    with open(B.out / "MANIFEST.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(B.rows[0].keys()))
        w.writeheader()
        w.writerows(B.rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--zip", action="store_true")
    ap.add_argument("--server-root", action="append", default=[],
                    help="absolute path of a server copy of the repository whose paths appear in records")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; move it away first (nothing is overwritten)")
    out.mkdir(parents=True)
    configure_paths(a.server_root)
    B = Bundle(out)
    build_results(B)
    build_weights(B)
    for name in ("LICENSE", "NOTICE", "CITATION.cff"):
        B.add(ROOT / name, name, ".")
    B.add(ROOT / "scripts" / "bundle_recompute_headline.py", "recompute_headline.py", ".")
    B.add(ROOT / "scripts" / "bundle_README_rerun_v2.md", "README.md", ".")
    left = [r["path"] for r in B.rows if Path(r["path"]).suffix.lower() in TEXT_EXT
            and any(m in (out / r["path"]).read_text(encoding="utf-8") for m in LEFTOVER_MARKS)]
    if left:
        sys.exit(f"absolute paths survived in {len(left)} text files (pass --server-root?): {left[:5]}")
    write_manifest(B)
    by = {}
    for r in B.rows:
        by.setdefault(r["part"], [0, 0])
        by[r["part"]][0] += 1
        by[r["part"]][1] += r["bytes"]
    for p, (n, b) in sorted(by.items()):
        print(f"{p:22s} {n:6d} files {b / 2**20:9.1f} MiB")
    print("paths made relative in", sum(r["paths_made_relative"] for r in B.rows), "text files")
    if a.zip:
        for p in sorted(by):
            if p == ".":
                continue
            z = out.parent / f"{out.name}_{p}.zip"
            with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
                for f in sorted((out / p).rglob("*")):
                    if f.is_file():
                        zf.write(f, f"{p}/{f.relative_to(out / p).as_posix()}")
            print("wrote", z.name, f"{z.stat().st_size / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
