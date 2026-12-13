"""Find quantitative claims in the manuscript that nothing re-derives.

verify_manuscript_claims.py proves that the numbers it knows about are right. It says nothing about
the numbers it has never heard of, and that gap is exactly how this paper's errors happened: the
escalation section carried four mutually inconsistent number sets, and the pretraining ablation shipped
a false positive, because neither was in the harness.

This walks the LaTeX, pulls out every number that reads like a result, and reports which are covered.
Coverage is by VALUE (a claim is covered if the harness checks that value in that neighbourhood of the
paper), which is deliberately loose -- it is a triage tool for finding blind spots, not a proof.

Known limitation, established by self-test rather than assumed: because matching is by value and not
by position, a WRONG number that happens to coincide with a legitimate value elsewhere in the paper
passes silently. Injecting a fabricated AUROC of 0.987 into the README was not flagged, because 0.987
appears legitimately in the framing table; the stale 5.21 alongside it was caught. So a clean report
means "no number here is unknown to the paper", not "every number here is right". Only
verify_manuscript_claims.py establishes the latter.

    python tools/audit_claims.py                 # summary by section
    python tools/audit_claims.py --uncovered     # list the blind spots
    python tools/audit_claims.py --dupes         # same quantity stated with different values
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"
VERIFIER = ROOT / "scripts" / "verify_manuscript_claims.py"

SOURCES = ["prism_breath.tex", "appendix_additions.tex", "appendix_evals.tex",
           "appendix_reviewer_analyses.tex", "appendix_selection.tex",
           "appendix_reproducibility.tex", "prism_breath_supplementary.tex"]

# Reader-facing prose outside the manuscript. The semantics differ: for the LaTeX the question is
# "does anything re-derive this?", but a number on the front page has no business existing unless the
# paper already claims it. The README advertised a superseded model for several commits precisely
# because nothing checked it, so these are audited for AGREEMENT, not for derivation.
MD_SOURCES = ["README.md", "dist/respsalience-weights-v1/README.md"]

# Result-like numbers stated by the CURRENT manuscript (the JBHI submission, which is edited outside this
# repository), one per line, extracted with NUM by --write-claimed. README.md describes that manuscript, so
# when this file exists the README is checked against it instead of the earlier manuscript in this folder.
# Regenerate it whenever the paper changes:
#     python tools/audit_claims.py --write-claimed main.tex supplement.tex
CLAIMED = MS / "claimed_values.txt"

# A "result" number: 3-decimal metrics, p-values, percentages, and 2-decimal rates. Deliberately
# excludes years, reference numbers, section numbers and table geometry.
NUM = re.compile(r"(?<![\w.])(\d\.\d{2,3}|\d{1,3}\.\d\\?%|\d{1,3}\\%|\d+\.\d+\{?\\?times)")
PVAL = re.compile(r"p\s*[=<]\s*\$?([\d.]+(?:\{?\\times\}?10\^\{?-?\d+\}?)?)")


def strip_comments(t):
    return "\n".join(l for l in t.splitlines() if not l.lstrip().startswith("%"))


def sections(text):
    """Map each line to the most recent \\section/\\subsection label, for grouping."""
    out, cur = [], "(preamble)"
    for line in text.splitlines():
        m = re.search(r"\\(?:sub)?section\*?\{([^}]*)\}", line)
        if m:
            cur = m.group(1)[:48]
        out.append(cur)
    return out


def verifier_values():
    """Every literal the harness checks, as rounded strings."""
    t = VERIFIER.read_text(encoding="utf-8")
    vals = set()
    for m in re.finditer(r"ck\.add\(\s*[^,]+,\s*([-\d.e+]+)", t):
        try:
            v = float(m.group(1))
        except ValueError:
            continue
        vals.add(f"{v:.3f}")
        vals.add(f"{v:.2f}")
        vals.add(f"{v:.1f}")
    # Tuples of claimed values, e.g. ("<2mo", 0.650, 0.939)
    for m in re.finditer(r"\(\s*\"[^\"]+\",\s*([\d.]+),\s*([\d.]+)\s*\)", t):
        for g in m.groups():
            v = float(g)
            vals.update({f"{v:.3f}", f"{v:.2f}", f"{v:.1f}"})
    return vals


def manuscript_values():
    """Every result-like number the manuscript itself states, as rounded strings."""
    vals = set()
    for src in SOURCES:
        p = MS / src
        if not p.exists():
            continue
        for line in strip_comments(p.read_text(encoding="utf-8", errors="ignore")).splitlines():
            for m in NUM.finditer(line):
                try:
                    v = float(re.sub(r"[\\%a-z{}]", "", m.group(1)))
                except ValueError:
                    continue
                vals.update({f"{v:.3f}", f"{v:.2f}", f"{v:.1f}"})
    return vals


def tex_numbers(text):
    """Result-like numbers in LaTeX source (comments stripped), as floats."""
    out = []
    for line in strip_comments(text).splitlines():
        for m in NUM.finditer(line):
            try:
                out.append(float(re.sub(r"[\\%a-z{}]", "", m.group(1))))
            except ValueError:
                continue
    return out


def claimed_values():
    """The current manuscript's numbers from CLAIMED, as rounded strings; empty if the file is absent."""
    vals = set()
    if CLAIMED.exists():
        for line in CLAIMED.read_text(encoding="utf-8").splitlines():
            s = line.split("#", 1)[0].strip()
            if s:
                v = float(s)
                vals.update({f"{v:.3f}", f"{v:.2f}", f"{v:.1f}"})
    return vals


def write_claimed(paths):
    """Write CLAIMED from the current manuscript's LaTeX files."""
    vals = set()
    for p in paths:
        vals.update(tex_numbers(Path(p).read_text(encoding="utf-8", errors="ignore")))
    head = ("# Result-like numbers stated in the current manuscript and its supplement, one per line.\n"
            "# Written by: python tools/audit_claims.py --write-claimed " + " ".join(Path(p).name for p in paths) + "\n"
            "# README.md is checked against these values (tools/audit_claims.py --strict).\n")
    CLAIMED.write_text(head + "".join(f"{v:g}\n" for v in sorted(vals)), encoding="utf-8", newline="\n")
    print(f"wrote {len(vals)} values to {CLAIMED.relative_to(ROOT)}")


def audit_markdown(known, readme_known=None):
    """Flag numbers in reader-facing Markdown that neither the manuscript nor the harness states.

    README.md is checked against readme_known (the current manuscript's numbers) when that is given."""
    bad = 0
    print("\nMARKDOWN AGREEMENT (numbers the paper does not claim)")
    print("-" * 82)
    for src in MD_SOURCES:
        p = ROOT / src
        if not p.exists():
            continue
        ref = readme_known if (src == "README.md" and readme_known) else known
        stale, n = [], 0
        in_code = False
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines()):
            if line.lstrip().startswith("```"):
                in_code = not in_code
                continue
            # Code blocks, links and badges carry versions and ids, not claims.
            if in_code or "http" in line or line.lstrip().startswith("["):
                continue
            for m in NUM.finditer(line):
                num = re.sub(r"[\\%a-z{}]", "", m.group(1))
                try:
                    v = float(num)
                except ValueError:
                    continue
                if v > 1000 or (v == int(v) and v < 10):
                    continue
                n += 1
                # Against the current manuscript, a number must match at its own stated precision (6.42 needs a
                # 6.42 in the paper, not any 6.4); the earlier reference keeps the loose 3/2/1-decimal match.
                prec = (min(3, len(num.split(".")[1])),) if (ref is readme_known and readme_known and "." in num) else (3, 2, 1)
                if not any(f"{v:.{d}f}" in ref for d in prec):
                    stale.append((i + 1, m.group(1), line.strip()[:78]))
        flag = "OK" if not stale else f"{len(stale)} UNMATCHED"
        against = "  (vs current manuscript)" if ref is readme_known and readme_known else ""
        print(f"  {src:46s} {n:>4d} numbers   {flag}{against}")
        for ln, raw, ctx in stale[:12]:
            print(f"      L{ln:<4d} {raw:>8s}  {ctx}")
        bad += len(stale)
    if bad:
        print(f"\n  {bad} number(s) appear in reader-facing docs but nowhere in the manuscript or")
        print("  the harness. Each is either stale or needs a claim behind it.")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uncovered", action="store_true")
    ap.add_argument("--dupes", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if reader-facing Markdown states a number the paper does not")
    ap.add_argument("--write-claimed", nargs="+", metavar="TEX",
                    help="write manuscript/claimed_values.txt from the current manuscript's LaTeX files and exit")
    a = ap.parse_args()
    if a.write_claimed:
        write_claimed(a.write_claimed)
        return 0

    covered = verifier_values()
    per_section = defaultdict(lambda: {"n": 0, "cov": 0, "miss": []})
    value_sites = defaultdict(list)

    for src in SOURCES:
        p = MS / src
        if not p.exists():
            continue
        text = strip_comments(p.read_text(encoding="utf-8", errors="ignore"))
        secs = sections(text)
        for i, line in enumerate(text.splitlines()):
            if line.lstrip().startswith("\\label") or "includegraphics" in line:
                continue
            for m in NUM.finditer(line):
                raw = m.group(1)
                try:
                    v = float(re.sub(r"[\\%a-z{}]", "", raw))
                except ValueError:
                    continue
                if v > 1000 or (v == int(v) and v < 10):      # counts and small integers: not metrics
                    continue
                key = f"{v:.3f}"
                sec = secs[i]
                rec = per_section[f"{src}:{sec}"]
                rec["n"] += 1
                hit = any(f"{v:.{d}f}" in covered for d in (3, 2, 1))
                if hit:
                    rec["cov"] += 1
                else:
                    rec["miss"].append((i + 1, raw, line.strip()[:90]))
                value_sites[key].append((src, i + 1, sec))

    tot = sum(r["n"] for r in per_section.values())
    cov = sum(r["cov"] for r in per_section.values())
    print(f"{'section':58s} {'claims':>7s} {'backed':>7s} {'gap':>5s}")
    print("-" * 82)
    for k in sorted(per_section, key=lambda x: -(per_section[x]["n"] - per_section[x]["cov"])):
        r = per_section[k]
        gap = r["n"] - r["cov"]
        if r["n"]:
            print(f"{k[:58]:58s} {r['n']:>7d} {r['cov']:>7d} {gap:>5d}")
    print("-" * 82)
    print(f"{'TOTAL':58s} {tot:>7d} {cov:>7d} {tot-cov:>5d}   "
          f"({100*cov/max(1,tot):.0f}% of result-like numbers re-derived)")
    print("\n  NOTE: coverage is detected by scanning ck.add(...) literals, so checks that parse their")
    print("  expected values out of the LaTeX at runtime are invisible here and counted as gaps.")
    print("  tab:fullmetric is one such: its 60 cells ARE verified. Trust the claim count printed by")
    print("  verify_manuscript_claims.py over this percentage.")

    if a.uncovered:
        print("\nUNBACKED (no harness check re-derives this value):")
        for k in sorted(per_section, key=lambda x: -(per_section[x]["n"] - per_section[x]["cov"])):
            r = per_section[k]
            if not r["miss"]:
                continue
            print(f"\n  {k}")
            for ln, raw, ctx in r["miss"][:14]:
                print(f"    L{ln:<5d} {raw:>8s}  {ctx}")
            if len(r["miss"]) > 14:
                print(f"    ... and {len(r['miss'])-14} more")

    if a.dupes:
        print("\nSAME VALUE IN MANY PLACES (check they mean the same thing):")
        for v, sites in sorted(value_sites.items(), key=lambda x: -len(x[1]))[:12]:
            if len(sites) < 3:
                continue
            where = ", ".join(f"{s}:{ln}" for s, ln, _ in sites[:6])
            print(f"  {v}  x{len(sites):<3d} {where}")

    md_bad = audit_markdown(covered | manuscript_values(), claimed_values())
    return 1 if (a.strict and md_bad) else 0


if __name__ == "__main__":
    raise SystemExit(main())
