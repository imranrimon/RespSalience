"""Paper production for the clean-outer v2 rerun: manuscript tables, figures and the central results manifest.

FROZEN before any clean prediction existed (2026-11-22), so the presentation of every table and figure is fixed in
advance and cannot be shaped by the numbers. Reads only frozen and addendum analysis outputs (plus the per-child
salience distributions for Fig. 3); writes NEW files to <out>/paper/ and never overwrites.

    python scripts/rerun_v2/rv2_paper.py            # after every analysis step (driver S33)
    ... --out <dir> --models-root <dir>             (legacy stand-ins only)

Outputs
  paper/tables/*.tex            Tables II, III, V (component ladder), VI (nine heads), VII, VIII, A7 and positive controls
  paper/figures/*.pdf|png       Figs. 3, 5, 6, 7, 9, 10 (PDF and 600-dpi PNG)
  paper/results_manifest.csv    every analysis manifest row, with figure_or_table_target filled
  paper/table_cells.csv         every number placed in a table, with its source file, row and column
  paper/figure_source_manifest.csv  each figure's source files (sha256) and script commit
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C          # noqa: E402

E_SYS, P_SYS = "RespSalience_clean_6seed_ensemble", "PRISM_clean_seed42"
BANDS = (("pooled", "All"), ("<2mo", "Under 2 months"), ("2-12mo", "2 to 12 months"), ("12-60mo", "12 to 60 months"))
EXAMPLE_INFANT = "ID-1323"          # pre-specified Fig. 3 child: tachypneic, under 2 months, reference rate 78
EXTRACTOR_NAMES = {"DeepPhys(100ep)": r"DeepPhys \cite{mcduff_deepphys}", "VIRENet": r"VIRENet \cite{infant_air}",
                   "EfficientPhys": r"EfficientPhys \cite{liu_efficientphys}", "PhysFormer": r"PhysFormer \cite{yu_physformer}",
                   "TS-CAN": r"TS-CAN \cite{liu_mttscan}"}
HEAD_NAMES = {"l1": "L1 regression", "huber": "Huber", "calib_margin": "Calibrated rate margin",
              "gaussian_nll": "Gaussian negative log-likelihood", "quantile": "Quantile", "salience": "Salience (distributional)",
              "ordinal": "Ordinal", "focal": "Focal (classification)", "bce": "Binary cross-entropy (classification)"}
CELLS: list = []
NAVY, ORANGE, GREY = "#1d4e6e", "#b5532a", "#8a8f94"


# ----------------------------------------------------------------------------- formatting
def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def sgn(x, d=3):
    return f"${x:+.{d}f}$"


def fp(p):
    """p with two significant digits; scientific below 0.001."""
    if p is None or not np.isfinite(p):
        return ""
    if p < 0.001:
        m, e = f"{p:.1e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"{float(f'{p:.2g}'):g}"


def bold(s, on):
    return f"\\textbf{{{s}}}" if on else s


def cell(table, row, col, text, src, src_row, src_col, value):
    CELLS.append({"table": table, "row": row, "column": col, "text": text, "source_file": src, "source_row": src_row,
                  "source_column": src_col, "value": value})
    return text


def write_new(path: Path, text: str):
    C.write_new(path, text)


def tex_table(env, caption, label, colspec, header, rows, note=None):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    return (f"\\begin{{{env}}}[!t]\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\centering\n\\footnotesize\n"
            f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
            + (f"\\par\\smallskip{{\\scriptsize {note}}}\n" if note else "") + f"\\end{{{env}}}\n")


# ----------------------------------------------------------------------------- inputs
class In:
    def __init__(s, out: Path, models_root: Path):
        s.out, s.models = out, models_root

    def csv(s, rel):
        f = s.out / rel
        if not f.is_file():
            C.stop(f"paper: missing input {rel}")
        return pd.read_csv(f, dtype={"subject_id": str})

    def has(s, rel):
        return (s.out / rel).is_file()


def one(df, ctx, **eq):
    m = np.ones(len(df), bool)
    for k, v in eq.items():
        m &= (df[k] == v).to_numpy()
    if m.sum() != 1:
        C.stop(f"paper: expected exactly one row for {ctx} {eq}, found {int(m.sum())}")
    return df[m].iloc[0], int(np.flatnonzero(m)[0])


# ----------------------------------------------------------------------------- tables
def table_ii(I):
    T, src_t, src_m = "Table II", "paired_tests_outer.csv", "primary_metrics.csv"
    pt, pm = I.csv(src_t), I.csv(src_m)
    rows = []
    for band, lab in BANDS:
        r, i = one(pt, "F1 AUROC", family="F1_system_A", metric="auroc", age_band=band)
        e_hi = r.value_a >= r.value_b
        rows.append([lab, cell(T, lab, "n", str(int(r.n)), src_t, i, "n", r.n),
                     cell(T, lab, "tachypneic", str(int(r.n_positive)), src_t, i, "n_positive", r.n_positive),
                     cell(T, lab, "PRISM AUROC", bold(f3(r.value_b), not e_hi), src_t, i, "value_b", r.value_b),
                     cell(T, lab, "RespSalience AUROC", bold(f3(r.value_a), e_hi), src_t, i, "value_a", r.value_a),
                     cell(T, lab, "delta [CI]", f"{sgn(r.delta)} [{sgn(r.ci_low)}, {sgn(r.ci_high)}]", src_t, i, "delta,ci_low,ci_high", r.delta),
                     cell(T, lab, "p", fp(r.p_value), src_t, i, "p_value", r.p_value),
                     cell(T, lab, "q", fp(r.q_value), src_t, i, "q_value", r.q_value)])
    e, ie = one(pm, "E pooled", system=E_SYS, age_band="pooled")
    p, ip = one(pm, "P pooled", system=P_SYS, age_band="pooled")
    for lab, col, lower_better, fmt in (("RR-MAE (breaths/min)", "rr_mae", True, f2), ("Sensitivity at WHO rule", "rate_rule_sens", False, f2),
                                        ("Specificity at WHO rule", "rate_rule_spec", False, f2)):
        e_b = (e[col] < p[col]) if lower_better else (e[col] > p[col])
        rows.append([lab, "", "", cell(T, lab, "PRISM", bold(fmt(p[col]), not e_b and e[col] != p[col]), src_m, ip, col, p[col]),
                     cell(T, lab, "RespSalience", bold(fmt(e[col]), e_b), src_m, ie, col, e[col]), "", "", ""])
    n_all = int(one(pt, "F1", family="F1_system_A", metric="auroc", age_band="pooled")[0].n_positive)
    cap = (f"RespSalience Against the Regression Baseline on the Full Cohort ($n = 332$, {n_all} Tachypneic; Clean Fold-Specific "
           "Flow). RespSalience Values Are for the Six-Seed Ensemble. $\\Delta$ Is RespSalience Minus PRISM-Breath With a "
           "Subject-Bootstrap 95\\% CI; $p$ Is a Paired DeLong Test and $q$ Its Benjamini-Hochberg Value Across the Four "
           "Comparisons of Family F1. The WHO Rule Thresholds Each Model's Rate Estimate")
    return tex_table("table*", cap, "tab:main-comparison", "@{}lccccccc@{}",
                     "Age band & $n$ & Tachypneic & PRISM-Breath AUROC & RespSalience AUROC & $\\Delta$ [95\\% CI] & $p$ & $q$", rows)


def table_iii(I):
    T, sm, sa = "Table III", "matched298_metrics.csv", "addendum_A6/paired_tests_addendum_A6.csv"
    m, a6 = I.csv(sm), I.csv(sa)
    E = m[m.system == E_SYS].reset_index(drop=True); P = m[m.system == P_SYS].reset_index(drop=True)
    if E["auroc_system"].nunique() != 1 or P["auroc_system"].nunique() != 1 or E["n"].nunique() != 1:
        C.stop("paper Table III: matched-set system values are not unique")
    r62, i62 = one(a6, "A6.2", test="paired DeLong")
    if abs(float(r62.value_b) - float(P["auroc_system"].iloc[0])) > 1e-9 or abs(float(r62.value_a) - float(E["auroc_system"].iloc[0])) > 1e-9:
        C.stop("paper Table III: A6.2 AUROCs disagree with matched298_metrics.csv")
    mc = {re.sub(r"^RespSalience clean ensemble vs (.*) \(WHO rate rule\)$", r"\1", r.comparison): (r, i)
          for i, r in a6.iterrows() if r.test == "exact McNemar"}
    rows = [[r"\textbf{RespSalience (proposed)}", "distribution",
             cell(T, "RespSalience", "MAE", f2(E["mae_system"].iloc[0]), sm, 0, "mae_system", E["mae_system"].iloc[0]),
             cell(T, "RespSalience", "AUROC", f3(E["auroc_system"].iloc[0]), sm, 0, "auroc_system", E["auroc_system"].iloc[0]), "", "", ""]]
    rmc, imc = mc["PRISM_clean_seed42"]
    rows.append(["PRISM-Breath (baseline)", "regression",
                 cell(T, "PRISM", "MAE", f2(P["mae_system"].iloc[0]), sm, int(m.index[m.system == P_SYS][0]), "mae_system", P["mae_system"].iloc[0]),
                 cell(T, "PRISM", "AUROC", f3(r62.value_b), sa, i62, "value_b", r62.value_b),
                 cell(T, "PRISM", "dAUROC", sgn(r62.delta), sa, i62, "delta", r62.delta),
                 cell(T, "PRISM", "DeLong p", fp(r62.p_value), sa, i62, "p_value", r62.p_value),
                 cell(T, "PRISM", "McNemar p (q)", f"{fp(rmc.p_value)} ({fp(rmc.q_value)})", sa, imc, "p_value,q_value", rmc.p_value)])
    for i, r in E.sort_values("auroc_baseline", ascending=False).iterrows():
        rm, im = mc[r.baseline]
        nm = EXTRACTOR_NAMES.get(r.baseline, r.baseline)
        rows.append([nm, "regression", cell(T, r.baseline, "MAE", f2(r.mae_baseline), sm, i, "mae_baseline", r.mae_baseline),
                     cell(T, r.baseline, "AUROC", f3(r.auroc_baseline), sm, i, "auroc_baseline", r.auroc_baseline),
                     cell(T, r.baseline, "dAUROC", sgn(r.delta), sm, i, "delta", r.delta),
                     cell(T, r.baseline, "DeLong p", fp(r.delong_p), sm, i, "delong_p", r.delong_p),
                     cell(T, r.baseline, "McNemar p (q)", f"{fp(rm.p_value)} ({fp(rm.q_value)})", sa, im, "p_value,q_value", rm.p_value)])
    n = int(E["n"].iloc[0])
    cap = (f"All Methods on the Matched {n}-Subject Set. $\\Delta$ and $p$ Are Paired Against RespSalience (Six-Seed Ensemble): "
           "DeLong for AUROC (Unadjusted, Secondary), Exact McNemar for the WHO Decision With Its Benjamini-Hochberg $q$ Across "
           "the Six Comparisons (Addendum A6)")
    return tex_table("table*", cap, "tab:extractor-comparison", "@{}llccccc@{}",
                     "Method & Read-out & RR-MAE $\\downarrow$ & AUROC $\\uparrow$ & $\\Delta$AUROC & DeLong $p$ & McNemar $p$ ($q$)", rows)


def table_v(I):
    T, sl, st, s3 = "Table V", "addendum_A1/ladder_rungs.csv", "addendum_A1/paired_tests_addendum_outer.csv", "addendum_A1/ladder_rung3_nested.csv"
    L, pt, r3 = I.csv(sl), I.csv(st), I.csv(s3)
    tests = {"R1": ("A1_ladder", "R1 E rate margin vs R0 regression-head rate margin"),
             "R2": ("A1_readout", "R2 E tachy score vs R1 E rate margin (same weights)")}
    rows = []
    for rung, what in (("R0", "regression head on the same encoder input; WHO rule on its rate"),
                       ("R1", "distribution target; WHO rule on the distribution mean"),
                       ("R2", "mass at or above the age threshold as the score")):
        r, i = one(L, rung, rung=rung, age_band="pooled")
        ch = ""
        if rung in tests:
            t, it = one(pt, rung, family=tests[rung][0], comparison=tests[rung][1], age_band="pooled")
            ch = cell(T, rung, "change", f"{sgn(t.delta)} [{sgn(t.ci_low)}, {sgn(t.ci_high)}], $p$ = {fp(t.p_value)}, $q$ = {fp(t.q_value)}",
                      st, it, "delta,ci,p,q", t.delta)
        dec = (f"{f3(r.who_rule_sens)} / {f3(r.who_rule_spec)}" if np.isfinite(r.who_rule_sens) and rung != "R2" else "")
        rows.append([rung, what, cell(T, rung, "AUROC", f"{f3(r.auroc)} [{f3(r.auroc_ci_low)}, {f3(r.auroc_ci_high)}]", sl, i, "auroc", r.auroc),
                     cell(T, rung, "MAE", f2(r.rr_mae) if np.isfinite(r.rr_mae) else "", sl, i, "rr_mae", r.rr_mae),
                     cell(T, rung, "sens/spec", dec, sl, i, "who_rule_sens,who_rule_spec", r.who_rule_sens), ch])
    r, i = one(r3, "R3", age_band="pooled")
    f4 = I.csv("paired_tests_nested.csv")
    t4, i4 = one(f4, "F4", family="F4_operating_point", age_band="pooled")
    rows.append(["R3", "per-band cut-off on the score, fitted on inner folds", "", "",
                 cell(T, "R3", "sens/spec", f"{f3(r.nested_op_sens)} / {f3(r.nested_op_spec)}", s3, i, "nested_op_sens,nested_op_spec", r.nested_op_sens),
                 cell(T, "R3", "change", f"vs WHO rule: McNemar $p$ = {fp(t4.p_value)}", "paired_tests_nested.csv", i4, "p_value", t4.p_value)])
    cap = ("Component Ladder on the Clean Cohort ($n = 332$; Addendum A1). Each Rung Changes One Element; $\\Delta$ Is the Paired "
           "AUROC Change Against the Rung Above With a Subject-Bootstrap 95\\% CI, DeLong $p$ and Its Benjamini-Hochberg $q$. "
           "Sensitivity/Specificity Are for the Rung's Decision Rule")
    return tex_table("table*", cap, "tab:component-isolation", "@{}lp{0.30\\linewidth}cccp{0.27\\linewidth}@{}",
                     "Rung & Change & AUROC [95\\% CI] & RR-MAE & Sens / Spec & $\\Delta$ vs.\\ rung above", rows)


def table_vi(I):
    T, sb, sp = "Table VI", "addendum_A5/ninehead_table.csv", "addendum_A5/paired_tests_addendum_A5_heads.csv"
    tb, tt = I.csv(sb), I.csv(sp)
    tests = {re.sub(r" head vs L1 head.*$", "", r.comparison): (r, i) for i, r in tt.iterrows()}
    order = ["l1"] + list(tb[tb["head"] != "l1"].sort_values("auroc")["head"])
    best = tb["auroc"].max()
    rows = []
    for h in order:
        r, i = one(tb, h, head=h)
        p = q = ""
        if h in tests:
            t, it = tests[h]
            p = cell(T, h, "p", fp(t.p_value), sp, it, "p_value", t.p_value); q = cell(T, h, "q", fp(t.q_value), sp, it, "q_value", t.q_value)
        mae = r.get("rr_mae", np.nan)
        rows.append([bold(HEAD_NAMES.get(h, h), r.auroc == best),
                     cell(T, h, "MAE", f2(mae) if np.isfinite(mae) else "", sb, i, "rr_mae", mae),
                     cell(T, h, "AUROC", bold(f"{f3(r.auroc)} [{f3(r.auroc_ci_low)}, {f3(r.auroc_ci_high)}]", r.auroc == best), sb, i, "auroc", r.auroc),
                     p, q])
    cap = (f"Nine Heads on One Frozen Clean PRISM-Breath Encoder per Fold (Identical Features, Children and Folds; Only the Loss "
           f"Changes; $n = {int(tb['n'].iloc[0])}$; Addendum A5.5). $p$ Is a Paired DeLong Test Against the L1 Head; $q$ Is "
           "Benjamini-Hochberg Corrected Across the Eight Comparisons")
    return tex_table("table", cap, "tab:frozen-encoder-heads", "@{}lcccc@{}",
                     "Objective & RR-MAE & AUROC [95\\% CI] & $p$ vs.\\ L1 & $q$", rows)


def table_vii(I):
    T, so, sl, sn = "Table VII", "operating_point_metrics.csv", "addendum_A1/ladder_rungs.csv", "paired_tests_nested.csv"
    op, L, pn = I.csv(so), I.csv(sl), I.csv(sn)
    rows = []
    for band, lab in BANDS[1:] + BANDS[:1]:
        o, io = one(op, band, ensemble="full_6seed", age_band=band)
        w, iw = one(L, band, rung="R1", age_band=band)
        if abs(o.who_rule_sens - w.who_rule_sens) > 1e-9 or abs(o.who_rule_spec - w.who_rule_spec) > 1e-9:
            C.stop(f"paper Table VII: WHO rule differs between operating_point_metrics and ladder R1 ({band})")
        t, it = one(pn, band, family="F4_operating_point", age_band=band)
        ws, ns = o.who_rule_sens, o.nested_op_sens
        rows.append([lab, "WHO rule",
                     cell(T, lab + " WHO", "sens", f"{bold(f3(ws), ws > ns)} [{f2(w.who_rule_sens_ci_low)}, {f2(w.who_rule_sens_ci_high)}]", sl, iw, "who_rule_sens", ws),
                     cell(T, lab + " WHO", "spec", f"{bold(f3(o.who_rule_spec), o.who_rule_spec > o.nested_op_spec)} [{f3(w.who_rule_spec_ci_low)}, {f3(w.who_rule_spec_ci_high)}]", sl, iw, "who_rule_spec", o.who_rule_spec),
                     ""])
        rows.append([lab, "Per-band cut point",
                     cell(T, lab + " cut", "sens", f"{bold(f3(ns), ns > ws)} [{f2(o.nested_op_sens_ci_low)}, {f2(o.nested_op_sens_ci_high)}]", so, io, "nested_op_sens", ns),
                     cell(T, lab + " cut", "spec", f"{bold(f3(o.nested_op_spec), o.nested_op_spec > o.who_rule_spec)} [{f3(o.nested_op_spec_ci_low)}, {f3(o.nested_op_spec_ci_high)}]", so, io, "nested_op_spec", o.nested_op_spec),
                     cell(T, lab, "McNemar p (q)", f"{fp(t.p_value)} ({fp(t.q_value)})", sn, it, "p_value,q_value", t.p_value)])
    cap = ("Decision Rules for RespSalience With the Model and Scores Fixed (Six-Seed Ensemble, $n = 332$). The WHO Rule Thresholds "
           "the Rate Estimate; the Per-Band Rule Thresholds the Tachypnea Score at the Largest Cut Point Reaching a Sensitivity of "
           "0.70 on Strict Inner-Fold Out-of-Fold Predictions (Fewer Than Five Positives: Pooled Cut Point). Subject-Bootstrap "
           "95\\% CIs; Exact McNemar With Benjamini-Hochberg $q$ (Family F4)")
    return tex_table("table*", cap, "tab:neonatal-recovery", "@{}llccc@{}",
                     "Band & Decision rule & Sensitivity & Specificity & McNemar $p$ ($q$)", rows)


def table_viii(I):
    T, st, sn = "Table VIII", "triage_metrics.csv", "paired_tests_nested.csv"
    tm, pn = I.csv(st), I.csv(sn)
    rows = []
    for pol, lab in (("rate-interval triage", "RespSalience rate with nested empirical interval"),
                     ("salience score triage", r"\textbf{RespSalience probability mass}"),
                     ("salience triage + mandatory referral of all <2mo", "Probability mass, every infant under 2 months referred")):
        r, i = one(tm, pol, ensemble="full_6seed", policy=pol, age_band="pooled")
        u2 = tm[(tm.ensemble == "full_6seed") & (tm.policy == pol) & (tm.age_band == "<2mo")]
        u2c = (cell(T, lab, "<2mo cleared", str(int(u2.iloc[0].tachypneic_cleared)), st, int(u2.index[0]), "tachypneic_cleared", u2.iloc[0].tachypneic_cleared)
               if len(u2) else "0 (all referred)")
        rows.append([lab, cell(T, lab, "burden", f"{100 * r.onward_burden:.1f}\\%", st, i, "onward_burden", r.onward_burden),
                     cell(T, lab, "alerts", str(int(r.alerted)), st, i, "alerted", r.alerted),
                     cell(T, lab, "referred", str(int(r.referred)), st, i, "referred", r.referred),
                     cell(T, lab, "cleared", str(int(r.tachypneic_cleared)), st, i, "tachypneic_cleared", r.tachypneic_cleared), u2c])
    f5 = pn[(pn.family == "F5_triage") & (pn.age_band == "pooled")]
    note = "; ".join(f"{r['comparison']}, {r.get('metric', '')} ($n$ = {int(r['n'])}): exact McNemar $p$ = {fp(r['p_value'])}, "
                     f"$q$ = {fp(r['q_value'])}" for _, r in f5.iterrows())
    cap = ("Triage Read-Outs on the Identical Cohort ($n = 332$). Cut-Offs and Intervals Are Fitted on Strict Inner-Fold Out-of-Fold "
           "Predictions Only. Burden Is Refer Plus Alert. ``Cleared'' Counts Tachypneic Children Cleared as Normal. The Interval Is an "
           "Empirical Heuristic Without a Finite-Sample Coverage Guarantee")
    return tex_table("table*", cap, "tab:triage-comparison", "@{}p{0.36\\linewidth}ccccc@{}",
                     "Triage read-out & Burden & Alerts & Referred & Tachypneic cleared & Under 2 months cleared", rows, note=note)


def table_a7(I):
    T = "Table A7"
    sel = I.csv("addendum_A7/selection_summary.csv")
    import json
    js = json.loads((I.out / "addendum_A7" / "selection.json").read_text(encoding="utf-8"))
    if js["selected_config"] is None:
        return tex_table("table", "Extended Model (Addendum A7): Inner-Fold Selection", "tab:a7", "@{}lcc@{}",
                         "Configuration (C1 C2 C3) & Inner AUROC & Inner WHO balanced accuracy (mean)",
                         [[r.config, f3(r.auroc), f3(r.ba_mean)] for r in sel.itertuples()],
                         note="No configuration improved on the inner folds; no outer model was trained.")
    tt = I.csv("addendum_A7/paired_tests_addendum_A7.csv")
    rows = [[r.test_id, r.comparison, cell(T, r.test_id, "a", f3(r.value_a), "addendum_A7/paired_tests_addendum_A7.csv", i, "value_a", r.value_a),
             cell(T, r.test_id, "b", f3(r.value_b), "addendum_A7/paired_tests_addendum_A7.csv", i, "value_b", r.value_b),
             fp(r.p_value), fp(r.q_value), (f3(r.mde80) if np.isfinite(r.mde80) else "")] for i, r in tt.iterrows()]
    cap = (f"Extended Model (Addendum A7, Configuration {js['selected_config']}, {js['selected_read_out']} Read-Out, Selected on the Inner "
           "Folds Only) on the Outer Folds. Benjamini-Hochberg $q$ Across T1--T5; MDE80 Is the Smallest Difference Each Test Detects "
           "With 80\\% Power")
    return tex_table("table*", cap, "tab:a7", "@{}llccccc@{}", "Test & Comparison & Extended & Comparator & $p$ & $q$ & MDE80", rows)


def table_controls(I):
    js = __import__("json").loads((I.out / "addendum_A5" / "controls_verdicts.json").read_text(encoding="utf-8"))
    pk = I.csv("addendum_A5/planted_peak_summary.csv")
    pk = pk[pk.age_band == "pooled"]
    rows = []
    for (kind, lev), g in pk.groupby(["kind", "level"], sort=False):
        lab = f"planted, amplitude {lev:g}" if kind == "planted" else {"decoy_half": "decoy at half the rate",
                                                                         "decoy_minus20": "decoy at rate $-$ 20"}.get(kind, kind)
        val = {r.rule: r.rate for r in g.itertuples()}
        rows.append([lab, f2(val.get("loose", np.nan)), f2(val.get("strict", np.nan)), f2(val.get("argmax", np.nan))])
    a1 = js["A5.1"]
    note = (f"A5.1: power at MDE80 outside [0.70, 0.90] for {a1['mde80_off']} of {a1['rows']} AUROC tests; false-positive rate above "
            f"0.075 for {a1['size_inflated']}. A5.3: the movement check flags a pure motion score: {js['A5.3']['check_flags_pure_motion_score']}.")
    return tex_table("table", "Positive Controls (Addendum A5): Detection Rate of the Frozen Spectral-Peak Rule With a Planted "
                     "Peak at the True Rate and at Decoy Rates (Children With Reference Rate $\\geq 60$)", "tab:s-positive-controls",
                     "@{}lccc@{}", "Signal & Loose rule & Strict rule & Arg-max", rows, note=note)


# ----------------------------------------------------------------------------- figures
def fig_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.linewidth": 0.7,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    return plt


def save(fig, base: Path, sources, FIGS):
    for ext in ("pdf", "png"):
        p = base.with_suffix("." + ext)
        if p.exists():
            C.stop(f"{p} exists: never overwritten")
        fig.savefig(p, dpi=600, bbox_inches="tight", facecolor="white")
    FIGS.append({"figure": base.name, "files": f"{base.name}.pdf|{base.name}.png",
                 "sources": "|".join(f"{s}:{C.sha256_file(src)[:16]}" for s, src in sources)})


def fig3(I, plt, d, FIGS):
    coh = C.load_cohort().set_index("subject_id")
    k = int(coh.at[EXAMPLE_INFANT, "outer_fold"])
    sal, rates, scores, srcs = [], [], [], []
    for s in range(6):
        f = I.models / "primary" / f"outer{k}" / f"seed{s}" / "salience_distributions.npz"
        z = np.load(f, allow_pickle=False)
        ids = [str(x) for x in z["subject_id"]]
        q = ids.index(EXAMPLE_INFANT)
        sal.append(np.asarray(z["saln"][q], float)); bins = np.asarray(z["bins_bpm"], float)
        p = pd.read_csv(f.parent / "predictions.csv", dtype={"subject_id": str}).set_index("subject_id")
        rates.append(float(p.at[EXAMPLE_INFANT, "pred_rr_bpm"])); scores.append(float(p.at[EXAMPLE_INFANT, "tachy_score"]))
        srcs.append((f"models/primary/outer{k}/seed{s}/salience_distributions.npz", f))
    m = np.mean(sal, 0)                                   # display only: the numbers below follow the ensemble rule
    rhat, pbar = float(np.mean(rates)), float(np.mean(scores))
    thr, true = float(coh.at[EXAMPLE_INFANT, "threshold_bpm"]), float(coh.at[EXAMPLE_INFANT, "gt_rr_bpm"])
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.plot(bins, m, color=NAVY, lw=1.3)
    ax.fill_between(bins[bins >= thr], 0, m[bins >= thr], color="#bcc9d4", lw=0, label=f"mass at or above {thr:g} = {pbar:.2f}")
    ax.axvline(thr, color="0.25", ls="--", lw=0.9); ax.axvline(true, color="0.1", lw=1.0)
    ax.annotate(f"estimated\nrate {rhat:.0f}", xy=(rhat, 0), xytext=(rhat, m.max() * 0.35), ha="center", color=ORANGE, fontsize=6.8,
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.8))
    ax.text(thr - 1, m.max() * 0.95, f"WHO cutoff\n{thr:g}", ha="right", va="top", fontsize=6.8, color="0.2")
    ax.text(true + 1, m.max() * 0.95, f"true rate\n{true:g}", ha="left", va="top", fontsize=6.8, color="0.1")
    ax.set_xlim(6, 90); ax.set_ylim(0, m.max() * 1.15); ax.set_xlabel("Respiratory rate (breaths/min)"); ax.set_ylabel("Salience $s(r)$")
    ax.legend(loc="upper left", frameon=False)
    save(fig, d / "Fig3_example_infant", srcs, FIGS); plt.close(fig)
    return {"rhat": rhat, "p": pbar}


def fig5(I, plt, d, FIGS):
    E = I.csv("predictions/primary_ensemble/primary_ensemble.csv"); P = I.csv("predictions/prism_clean/prism_clean.csv")
    ab = I.csv("age_band_metrics.csv"); pm = I.csv("primary_metrics.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for df, col, lab in ((P, GREY, "PRISM-Breath"), (E, NAVY, "RespSalience")):
        ax[0].scatter(df.gt_rr_bpm, df.pred_rr_bpm, s=7, color=col, alpha=0.65, lw=0, label=lab)
    ax[0].plot([6, 100], [6, 100], color="0.6", lw=0.7)
    ax[0].axvspan(60, 100, color="#c0603a", alpha=0.07)
    ax[0].set_xlabel("Reference rate (breaths/min)"); ax[0].set_ylabel("Predicted rate (breaths/min)")
    ax[0].set_title("(a) Predicted vs. reference rate", loc="left"); ax[0].legend(frameon=False, loc="upper left")
    labs = [lab for _, lab in BANDS]
    for off, sysn, col, lab in ((-0.17, P_SYS, GREY, "PRISM-Breath"), (0.17, E_SYS, NAVY, "RespSalience")):
        v, lo, hi = [], [], []
        for band, _ in BANDS:
            src = pm if band == "pooled" else ab
            r = one(src, sysn, system=sysn, age_band=band)[0]
            v.append(r.auroc); lo.append(r.auroc - r.auroc_ci_low); hi.append(r.auroc_ci_high - r.auroc)
        ax[1].errorbar(np.arange(4) + off, v, yerr=[lo, hi], fmt="o", ms=4, color=col, capsize=2, lw=0.9, label=lab)
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labs, rotation=0); ax[1].set_ylabel("Tachypnea AUROC")
    ax[1].set_ylim(0.4, 1.02); ax[1].axhline(0.5, color="0.8", lw=0.6)
    ax[1].set_title("(b) AUROC by WHO age band (95% CI)", loc="left"); ax[1].legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=2)
    save(fig, d / "Fig5_salience", [(s, I.out / s) for s in ("predictions/primary_ensemble/primary_ensemble.csv",
                                     "predictions/prism_clean/prism_clean.csv", "age_band_metrics.csv", "primary_metrics.csv")], FIGS)
    plt.close(fig)


def fig6(I, plt, d, FIGS):
    m = I.csv("matched298_metrics.csv")
    E = m[m.system == E_SYS]; P = m[m.system == P_SYS]
    pts = [("RespSalience", E.mae_system.iloc[0], E.auroc_system.iloc[0], NAVY), ("PRISM-Breath", P.mae_system.iloc[0], P.auroc_system.iloc[0], ORANGE)]
    pts += [(r.baseline.replace("(100ep)", ""), r.mae_baseline, r.auroc_baseline, GREY) for r in E.itertuples()]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for name, x, y, col in pts:
        ax.scatter([x], [y], s=26, color=col, zorder=3)
    xs, ys = [q[1] for q in pts], [q[2] for q in pts]
    ax.set_xlim(min(xs) - 0.15, max(xs) + 0.45); ax.set_ylim(min(ys) - 0.02, max(ys) + 0.02)
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); placed = []
    for name, x, y, col in sorted(pts, key=lambda q: -q[2]):             # greedy: first offset that overlaps nothing
        for dx, dy, ha in ((4, 4, "left"), (4, -10, "left"), (-4, 4, "right"), (-4, -10, "right"), (4, 12, "left"), (4, -18, "left")):
            t = ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.5, ha=ha,
                            color=col if col != GREY else "0.3")
            bb = t.get_window_extent(renderer=rend).expanded(1.05, 1.15)
            if not any(bb.overlaps(o) for o in placed):
                placed.append(bb); break
            t.remove()
        else:
            placed.append(ax.annotate(name, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=6.5,
                                      color=col if col != GREY else "0.3").get_window_extent(renderer=rend))
    ax.set_xlabel("RR-MAE (breaths/min)  $\\leftarrow$ better"); ax.set_ylabel("Tachypnea AUROC  better $\\rightarrow$")
    ax.set_title(f"Matched set ($n$ = {int(E.n.iloc[0])})", loc="left")
    save(fig, d / "Fig6_mae_vs_auroc", [("matched298_metrics.csv", I.out / "matched298_metrics.csv")], FIGS); plt.close(fig)


def fig7(I, plt, d, FIGS):
    L = I.csv("addendum_A1/ladder_rungs.csv"); pt = I.csv("addendum_A1/paired_tests_addendum_outer.csv")
    rs = [one(L, r, rung=r, age_band="pooled")[0] for r in ("R0", "R1", "R2")]
    labs = ["R0 regression head\n(rate margin)", "R1 distribution target\n(mean rate margin)", "R2 mass above\nthe threshold"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    y = np.arange(3)[::-1]
    ax.barh(y, [r.auroc for r in rs], xerr=[[r.auroc - r.auroc_ci_low for r in rs], [r.auroc_ci_high - r.auroc for r in rs]],
            color=[GREY, "#7fa3bf", NAVY], height=0.55, error_kw=dict(lw=0.8, capsize=2))
    for (fam, comp), yy in ((("A1_ladder", "R1 E rate margin vs R0 regression-head rate margin"), y[1]),
                            (("A1_readout", "R2 E tachy score vs R1 E rate margin (same weights)"), y[2])):
        t = one(pt, comp, family=fam, comparison=comp, age_band="pooled")[0]
        ax.text(0.505, yy, f"{t.delta:+.3f}, p = {fp(t.p_value)}", va="center", fontsize=6.3, color="white")
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=6.5); ax.set_xlim(0.5, 1.0); ax.set_xlabel("Tachypnea AUROC (95% CI)")
    save(fig, d / "Fig7_isolation", [("addendum_A1/ladder_rungs.csv", I.out / "addendum_A1/ladder_rungs.csv"),
                                     ("addendum_A1/paired_tests_addendum_outer.csv", I.out / "addendum_A1/paired_tests_addendum_outer.csv")], FIGS)
    plt.close(fig)


def fig9(I, plt, d, FIGS):
    tm = I.csv("triage_metrics.csv"); ec = I.csv("empirical_interval_coverage.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
    bands = [b for b, _ in BANDS[1:]] + ["pooled"]; labs = [l for _, l in BANDS[1:]] + ["All"]
    for off, pol, col, lab in ((-0.18, "rate-interval triage", GREY, "rate with interval"), (0.18, "salience score triage", NAVY, "probability mass")):
        v = [one(tm, pol, ensemble="full_6seed", policy=pol, age_band=b)[0].onward_burden for b in bands]
        ax[0].bar(np.arange(4) + off, v, width=0.34, color=col, label=lab)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(labs, fontsize=6.5); ax[0].set_ylabel("Onward burden (refer + alert)")
    ax[0].set_title("(a) Triage burden by age band", loc="left"); ax[0].legend(frameon=False)
    cv = [one(ec, b, ensemble="full_6seed", age_band=b)[0] for b in bands]
    ax[1].bar(range(4), [c.empirical_coverage for c in cv], color=NAVY, width=0.5)
    ax[1].axhline(0.80, color=ORANGE, ls="--", lw=0.9); ax[1].text(1.5, 0.885, "target 0.80", fontsize=6.3, color=ORANGE, ha="center")
    for i, c in enumerate(cv):
        ax[1].text(i, c.empirical_coverage + 0.02, f"{c.mean_width_bpm:.0f} bpm", ha="center", fontsize=6.2)
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labs, fontsize=6.5); ax[1].set_ylim(0, 1.05)
    ax[1].set_ylabel("Empirical coverage"); ax[1].set_title("(b) Nested out-of-fold rate intervals ($\\alpha$ = 0.20)", loc="left")
    fig.tight_layout(w_pad=2)
    save(fig, d / "Fig9_triage_intervals", [("triage_metrics.csv", I.out / "triage_metrics.csv"),
                                            ("empirical_interval_coverage.csv", I.out / "empirical_interval_coverage.csv")], FIGS)
    plt.close(fig)


def fig10(I, plt, d, FIGS):
    cb = I.csv("calibration_bins.csv"); dc = I.csv("addendum_A5/decision_curve.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for sysn, col, lab in ((P_SYS, GREY, "PRISM-Breath"), (E_SYS, NAVY, "RespSalience")):
        g = cb[(cb.system == sysn) & (cb.n > 0)]
        if len(g):
            ax[0].plot(g.mean_score, g.observed_rate, "o-", color=col, ms=3.5, lw=1.0, label=lab)
    ax[0].plot([0, 1], [0, 1], color="0.6", lw=0.7); ax[0].set_xlabel("Mean predicted score"); ax[0].set_ylabel("Observed tachypnea rate")
    ax[0].set_title("(a) Reliability (ten equal-width bins)", loc="left"); ax[0].legend(frameon=False)
    ax[1].plot(dc.p_t, dc.nb_E, color=NAVY, lw=1.3, label="RespSalience")
    ax[1].fill_between(dc.p_t, dc.nb_E_ci_low, dc.nb_E_ci_high, color=NAVY, alpha=0.12, lw=0)
    ax[1].plot(dc.p_t, dc.nb_P42, color=GREY, lw=1.1, label="PRISM-Breath")
    ax[1].plot(dc.p_t, dc.nb_treat_all, color=ORANGE, lw=0.9, ls="--", label="treat all")
    ax[1].axhline(0, color="0.3", lw=0.7, label="treat none"); ax[1].axvspan(0.05, 0.20, color="0.9", zorder=0)
    ax[1].set_ylim(-0.05, max(dc.nb_E.max(), dc.nb_treat_all.max()) * 1.15)
    ax[1].set_xlabel("Risk threshold $p_t$ (shaded: primary region)"); ax[1].set_ylabel("Net benefit")
    ax[1].set_title("(b) Decision curve (95% CI for RespSalience)", loc="left"); ax[1].legend(frameon=False, fontsize=6.3)
    fig.tight_layout(w_pad=2)
    save(fig, d / "Fig10_calibration_dca", [("calibration_bins.csv", I.out / "calibration_bins.csv"),
                                            ("addendum_A5/decision_curve.csv", I.out / "addendum_A5/decision_curve.csv")], FIGS)
    plt.close(fig)


# ----------------------------------------------------------------------------- manifest
TARGETS = [
    (r"^(RespSalience_clean_6seed_ensemble|PRISM_clean_seed42)\|", "Table II; Fig. 5"),
    (r"^F1_system_A\|", "Table II"), (r"^F3_rate_rule\|", "Table II (text)"), (r"^F2_matched_B\|", "matched85 control (text/supplement)"),
    (r"^RespSalience_matched85_6seed_ensemble\|", "matched85 control (text/supplement)"),
    (r"^matched298\|", "Table III; Fig. 6"), (r"^A6\.", "Table III"),
    (r"^A1_ladder\||^A1_readout\|", "Table V; Fig. 7"), (r"^A5\.5\|", "Table VI"),
    (r"^nested\|full_6seed\|", "Table VII"), (r"^triage\|full_6seed|^interval\|full_6seed", "Table VIII; Fig. 9"),
    (r"^A5\.4\|", "Fig. 10(b)"), (r"^spectral\|", "spectral-peak results (text)"), (r"^A7\.", "Table A7"),
    (r"^A5\.[123]\|", "positive controls (supplement)"), (r"^A2\.1\|", "MDE80 beside every test (supplement)"),
    (r"^A2\.2\|", "movement check (supplement)"), (r"^A3\|", "leave-one-site-out (supplement)"),
    (r"^A4\|", "pretraining control (supplement)"), (r"^A1\.3\|", "two-level bootstrap (supplement)"),
    (r"^A1_borderline\||^A1_prism6\|", "A1 secondary analyses (supplement)"),
    (r"^nested\|[AB]_seeds|^triage\|[AB]_seeds|^interval\|[AB]_seeds", "seed-half stability (supplement)"),
]
REQUIRED = ["claim_id", "analysis", "method", "run_name", "cohort", "n", "n_positive", "age_band", "seed_or_ensemble", "metric",
            "value", "ci_low", "ci_high", "p_value", "q_value", "prediction_file", "script_commit", "figure_or_table_target"]


def manifest(I):
    files = sorted(set(glob.glob(str(I.out / "results_manifest_*.csv")) + glob.glob(str(I.out / "addendum_A*" / "results_manifest_*.csv"))))
    if not files:
        C.stop("paper: no results manifests found")
    parts = []
    for f in files:
        d = pd.read_csv(f)
        d["source_manifest"] = str(Path(f).relative_to(I.out)).replace("\\", "/")
        parts.append(d)
    mf = pd.concat(parts, ignore_index=True)
    for c in REQUIRED:
        if c not in mf.columns:
            mf[c] = np.nan
    tgt = []
    for cid, old in zip(mf["claim_id"].astype(str), mf["figure_or_table_target"]):
        hit = next((t for pat, t in TARGETS if re.search(pat, cid)), "")
        tgt.append(old if isinstance(old, str) and old.strip() else hit)
    mf["figure_or_table_target"] = tgt
    rest = [c for c in mf.columns if c not in REQUIRED]
    return mf[REQUIRED + rest], files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--models-root", default=str(C.OUT / "models"))
    a = ap.parse_args()
    out = Path(a.out)
    if out.resolve() == C.OUT.resolve() and Path(a.models_root).resolve() != (C.OUT / "models").resolve():
        C.stop("real outputs refuse a different models root")
    I = In(out, Path(a.models_root))
    P = out / "paper"
    for sub in ("tables", "figures"):
        (P / sub).mkdir(parents=True, exist_ok=True)
    tables = {"tab_main_comparison": table_ii, "tab_extractor_comparison": table_iii, "tab_component_isolation": table_v,
              "tab_frozen_encoder_heads": table_vi, "tab_neonatal_recovery": table_vii, "tab_triage_comparison": table_viii,
              "tab_a7_extended": table_a7, "tab_s_positive_controls": table_controls}
    for name, fn in tables.items():
        write_new(P / "tables" / f"{name}.tex", fn(I))
        print("table", name)
    plt = fig_setup(); FIGS = []
    ex = fig3(I, plt, P / "figures", FIGS)
    for fn in (fig5, fig6, fig7, fig9, fig10):
        fn(I, plt, P / "figures", FIGS)
    print("figures:", [f["figure"] for f in FIGS], "| Fig. 3 annotations:", {k: round(v, 3) for k, v in ex.items()})
    gi = C.git_info()["commit"]
    fsm = pd.DataFrame(FIGS); fsm["script"] = "scripts/rerun_v2/rv2_paper.py"; fsm["script_commit"] = gi
    C.write_new_csv(P / "figure_source_manifest.csv", fsm)
    cells = pd.DataFrame(CELLS); cells["script_commit"] = gi
    C.write_new_csv(P / "table_cells.csv", cells)
    mf, files = manifest(I)
    C.write_new_csv(P / "results_manifest.csv", mf)
    untagged = int((mf["figure_or_table_target"].fillna("") == "").sum())
    print(f"results_manifest.csv: {len(mf)} rows from {len(files)} manifests; {untagged} rows without a table/figure target; "
          f"{len(cells)} table cells traced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
