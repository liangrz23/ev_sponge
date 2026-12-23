
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

from . import core
from .absence import PHASES
from . import simulate

RESULTS_DIR = simulate.RESULTS_DIR
RAW_DIR = os.path.join(RESULTS_DIR, "raw")
INTERMEDIATE_DIR = os.path.join(RESULTS_DIR, "intermediate")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
K = core.N_BIN
TOL = 1e-10

RUN_ROWS = []
CHECKS = []
ANALYSIS = []


def w_rows(P, Q):
    return np.abs(np.cumsum(P - Q, axis=1)[:, :-1]).sum(axis=1) / K


def add_run(table, row, col, value, unit, num="", den=""):
    RUN_ROWS.append((table, row, col, repr(float(value)), unit, num, den))


def add_check(name, scope, value, passed):
    CHECKS.append((name, scope, value, int(bool(passed))))


def summarise(table, quantity, values, unit):
    mean, half, j = core.mean_ci(values)
    ANALYSIS.append((table, quantity, repr(mean), repr(half), j, unit))
    return mean, half


def fmt(mean, half, digits):
    if not np.isfinite(half):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {half:.{digits}f}"


BASE_ROLES = ("matching", "screening", "absence", "final")


PHASE_LABEL = {
    "first_away": "First h slots away",
    "last_away": "Last h slots away",
    "return": "Return at t0",
    "after_return": "Next h slots",
}


def table_absence(lines, base_w):
    path = os.path.join(INTERMEDIATE_DIR, "absence_slots.csv")
    if not os.path.exists(path):
        return
    acc = defaultdict(lambda: defaultdict(list))
    recheck = []
    with open(path) as f:
        for r in csv.DictReader(f):
            key = r["phase"]
            if r["group"] == "away":
                acc[key]["q"].append(100 * float(r["q"]))
                acc[key]["a_off"].append(100 * float(r["a_off"]))
                acc[key]["w_away"].append(float(r["w"]))
                acc[key]["missing_group"].append(int(r["N_missing_return_group"]))
                acc[key]["missing_other"].append(int(r["N_missing_other"]))
            else:
                acc[key]["w_base"].append(float(r["w"]))
                ref = base_w.get(int(r["t"]))
                if ref is not None:
                    recheck.append(abs(ref - float(r["w"])))
    n_runs = 1
    cols = ("q", "a_off", "w_away", "w_base", "diff")
    units = {"q": "percent", "a_off": "percent", "w_away": "normalised storage level",
             "w_base": "normalised storage level", "diff": "normalised storage level"}
    table = {}
    for phase in PHASES:
        per_run = {c: [] for c in cols + ("missing_group", "missing_other")}
        a = acc[phase]
        vals = {c: float(np.mean(a[c])) for c in ("q", "a_off", "w_away", "w_base",
                                                 "missing_group", "missing_other")}
        vals["diff"] = vals["w_away"] - vals["w_base"]
        for c in per_run:
            per_run[c].append(vals[c])
        for c in cols:
            add_run("absence", phase, c, vals[c], units[c])
        table[phase] = {c: core.mean_ci(per_run[c]) for c in per_run}
        m, h = summarise("absence", f"paired_difference_{phase}", per_run["diff"],
                         "normalised storage level")
        ANALYSIS.append(("absence", f"interval_of_difference_excludes_zero_{phase}",
                         repr(float(abs(m) > h)), "", n_runs, "0/1"))
        summarise("absence", f"uncovered_vehicles_of_returning_group_{phase}",
                  per_run["missing_group"], "vehicles per hour")
        summarise("absence", f"uncovered_other_vehicles_{phase}",
                  per_run["missing_other"], "vehicles per hour")
        summarise("absence", f"relative_difference_{phase}",
                  [d / b for d, b in zip(per_run["diff"], per_run["w_base"])], "ratio")

    with open(os.path.join(TABLES_DIR, "absence.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["period"] + [f"{c}_{s}" for c in cols for s in ("mean", "ci95_half")] + ["n_runs"])
        for phase in PHASES:
            wr.writerow([PHASE_LABEL[phase]]
                        + [repr(x) for c in cols for x in table[phase][c][:2]]
                        + [table[phase]["q"][2]])
    lines.append("Reconstruction around an interruption of 2h hours (group leaves, then returns at t0)")
    lines.append(f"{'Period':22s}{'q_t (%)':>20s}{'a_t^off (%)':>20s}{'Interruption':>22s}"
                 f"{'Control':>22s}{'Difference':>22s}")
    for phase in PHASES:
        t = table[phase]
        lines.append(f"{PHASE_LABEL[phase]:22s}{fmt(*t['q'][:2], 3):>20s}{fmt(*t['a_off'][:2], 3):>20s}"
                     f"{fmt(*t['w_away'][:2], 5):>22s}{fmt(*t['w_base'][:2], 5):>22s}"
                     f"{fmt(*t['diff'][:2], 5):>22s}")
    lines.append(f"  runs: {n_runs}")
    lines.append("")

    cpath = os.path.join(INTERMEDIATE_DIR, "absence_checks.csv")
    with open(cpath) as f:
        rows = list(csv.DictReader(f))
    add_check("paired runs identical before the interruption", "absence",
              sum(int(r["identical_before_interruption"]) for r in rows),
              all(int(r["identical_before_interruption"]) for r in rows))
    add_check("paired hours per run", "absence",
              ",".join(sorted({r["n_paired_hours"] for r in rows})),
              len({r["n_paired_hours"] for r in rows}) == 1)
    drift = max(float(r["max_level_change_while_away"]) for r in rows)
    add_check("storage level frozen while away (max change)", "absence", repr(drift), drift == 0)
    ev = sum(int(r["events_of_group_while_away"]) for r in rows)
    add_check("charging events of the group while away", "absence", ev, ev == 0)
    miss = sorted({int(r["missing_return_group_at_return"]) for r in rows})
    add_check("vehicles of the group without record at return", "absence",
              ",".join(map(str, miss)), len(miss) == 1)
    exc = max(float(r["max_coverage_distance_minus_bound"]) for r in rows)
    add_check("coverage distance <= D_K max(q, a_off) (max excess)", "absence", repr(exc), exc <= TOL)
    gap = max(float(r["max_abs_gap_truth_vs_snapshot"]) for r in rows)
    add_check("true distribution rebuilt from stored levels (max gap)", "absence", repr(gap), gap <= TOL)
    if recheck:
        add_check("control error equals the replayed screening error (max gap)", "absence",
                  repr(max(recheck)), max(recheck) <= TOL)


def load_replays(tag):
    out = {}
    if tag == "base":
        for role in BASE_ROLES:
            path = os.path.join(INTERMEDIATE_DIR, f"replay_base_{role}.npz")
            if os.path.exists(path):
                out[role] = np.load(path)
    else:
        path = os.path.join(INTERMEDIATE_DIR, f"replay_{tag}.npz")
        if os.path.exists(path):
            out[tag] = np.load(path)
    return out


MATCH_ROWS = (
    ("verifiable", "Verifiable records (%)", "percent", 3),
    ("mismatch", "Identity mismatches among verifiable records (%)", "percent", 3),
    ("wrong_selection", "Incorrect selections (%)", "percent", 3),
    ("w_step", "Mean Wasserstein distance after one update", "normalised storage level", 6),
    ("bound", "Mean upper bound", "normalised storage level", 6),
)


def table_matching(lines, columns):
    per = {}
    for col, runs in columns.items():
        per[col] = defaultdict(dict)
        tot_viol = tot_viol_count = tot_steps = tot_cost_viol = tot_missing = 0
        max_cost_excess = -np.inf
        for run, z in runs.items():
            n_all, n_ver, n_mis = int(z["sc_m"].sum()), int(z["sc_ver"].sum()), int(z["sc_mis"].sum())
            n_no, n_multi = int(z["sc_no_entry"].sum()), int(z["sc_multiple"].sum())
            assert n_all == n_ver + n_no + n_multi and 0 <= n_mis <= n_ver
            m, r = z["fi_m"], z["fi_r"]
            valid = (m > 0) & (z["fi_missing"] == 0)
            tot_missing += int(((m > 0) & (z["fi_missing"] > 0)).sum())
            w = z["fi_w"][valid]
            u_min = np.minimum(z["fi_U_count"], z["fi_U_energy"])[valid]
            vals = {
                "verifiable": (100 * n_ver / n_all, n_ver, n_all),
                "mismatch": (100 * n_mis / n_ver, n_mis, n_ver),
                "wrong_selection": (100 * r[valid].sum() / m[valid].sum(),
                                    int(r[valid].sum()), int(m[valid].sum())),
                "w_step": (w.mean(), "", int(valid.sum())),
                "bound": (u_min.mean(), "", int(valid.sum())),
                "bound_count": (z["fi_U_count"][valid].mean(), "", int(valid.sum())),
                "bound_energy": (z["fi_U_energy"][valid].mean(), "", int(valid.sum())),
                "no_entry": (100 * n_no / n_all, n_no, n_all),
                "multiple_entries": (100 * n_multi / n_all, n_multi, n_all),
                "records_per_update": (m[valid].mean(), "", int(valid.sum())),
                "own_entry_deviation": (z["fi_d"][valid].mean(), "", int(valid.sum())),
            }
            unit = {k: u for k, _, u, _ in MATCH_ROWS}
            for k, (v, num, den) in vals.items():
                per[col][k][run] = float(v)
                add_run("matching", k, col, v, unit.get(k, ""), num, den)
            tot_steps += int(valid.sum())
            tot_viol += int((w > u_min + TOL).sum())
            tot_viol_count += int((w > z["fi_U_count"][valid] + TOL).sum())
            excess = (z["fi_cost_alg"] - m * z["fi_d"])[valid]
            tot_cost_viol += int((excess > 1e-6 * m[valid] + 1e-8).sum())
            max_cost_excess = max(max_cost_excess, float(excess.max()))
        add_check("updates with distance above min of the two bounds", f"matching/{col}",
                  f"{tot_viol} of {tot_steps}", tot_viol == 0)
        add_check("updates with distance above the count bound", f"matching/{col}",
                  f"{tot_viol_count} of {tot_steps}", tot_viol_count == 0)
        add_check("updates whose matching cost exceeds the identity cost beyond the tie tolerance",
                  f"matching/{col}",
                  f"{tot_cost_viol} of {tot_steps} (max excess {max_cost_excess:.3g})",
                  tot_cost_viol == 0)
        add_check("non-empty updates without a unique own entry", f"matching/{col}",
                  tot_missing, tot_missing == 0)

    names = list(columns)
    table = {k: {c: core.mean_ci(list(per[c][k].values())) for c in names} for k in per[names[0]]}
    with open(os.path.join(TABLES_DIR, "matching.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["metric"] + [f"{c}_{s}" for c in names for s in ("mean", "ci95_half", "n_runs")])
        for k in table:
            wr.writerow([k] + [repr(x) if i < 2 else x for c in names
                               for i, x in enumerate(table[k][c])])
    lines.append("Matching errors (left: exact records, right: noisy records)")
    lines.append(f"{'Metric':52s}" + "".join(f"{c:>24s}" for c in names))
    for k, label, _, digits in MATCH_ROWS:
        lines.append(f"{label:52s}" + "".join(f"{fmt(*table[k][c][:2], digits):>24s}" for c in names))
    lines.append("  runs: " + ", ".join(f"{c}={table['verifiable'][c][2]}" for c in names))
    lines.append("")

    if len(names) == 2:
        a, b = names
        common = sorted(set(per[a]["mismatch"]) & set(per[b]["mismatch"]))
        for k, unit in (("verifiable", "percentage points"), ("mismatch", "percentage points"),
                        ("wrong_selection", "percentage points"),
                        ("w_step", "normalised storage level"),
                        ("bound", "normalised storage level")):
            summarise("matching", f"{k}_{b}_minus_{a}",
                      [per[b][k][s] - per[a][k][s] for s in common], unit)
    for c in names:
        for k in ("w_step", "bound", "bound_count", "bound_energy", "no_entry",
                  "multiple_entries", "records_per_update", "own_entry_deviation"):
            summarise("matching", f"{k}_{c}", list(per[c][k].values()), "")
        summarise("matching", f"w_step_over_bound_{c}",
                  [per[c]["w_step"][s] / per[c]["bound"][s] for s in per[c]["w_step"]], "ratio")


SCREEN_ROWS = (
    ("N_total", "All records tested", "N_total"),
    ("F", "First records tested", "N_total"),
    ("R", "Later records tested", "N_total"),
    ("N_discard", "All records discarded", "N_total"),
    ("f", "First records discarded", "F"),
    ("u", "Later records retained", "R"),
    ("n", "All records retained", "N_total"),
    ("u_in_n", "Later records as a share of retained entries", "n"),
)


def table_screening(lines, runs):
    counts = defaultdict(dict)
    shares = defaultdict(dict)
    extra = defaultdict(dict)
    viol = n_windows = 0
    for run, z in runs.items():
        C = {k: int(z[f"win_{k}"].sum()) for k in ("N_total", "F", "R", "f", "u", "n_raw",
                                                   "n_added", "n_cut", "cut_first", "cut_later")}
        C["n"] = C["n_raw"]
        C["N_discard"] = C["R"] - C["u"] + C["f"]
        C["u_in_n"] = C["u"]
        assert C["n"] + C["N_discard"] == C["N_total"] and C["n"] == C["F"] - C["f"] + C["u"]
        for key, _, den in SCREEN_ROWS:
            share = 100 * C[key] / C[den]
            shares[key][run] = share
            add_run("screening", key, "share", share, "percent", C[key], C[den])
            if key != "u_in_n":
                counts[key][run] = C[key]
                add_run("screening", key, "count", C[key], "records")
        later_disc = C["R"] - C["u"]
        extra["later_records_discarded"][run] = later_disc
        extra["later_share_of_discarded_percent"][run] = 100 * later_disc / C["N_discard"]
        extra["entries_filled_in"][run] = C["n_added"]
        extra["entries_cut"][run] = C["n_cut"]
        extra["entries_cut_first_records"][run] = C["cut_first"]
        extra["entries_cut_later_records"][run] = C["cut_later"]
        extra["windows_with_fill"][run] = int((z["win_n_added"] > 0).sum())
        extra["windows_with_cut"][run] = int((z["win_n_cut"] > 0).sum())
        extra["windows_without_any_change"][run] = int(((z["win_f"] == 0) & (z["win_u"] == 0)).sum())
        extra["mean_first_records_per_window"][run] = z["win_F"].mean()
        extra["mean_retained_per_window"][run] = z["win_n_raw"].mean()
        extra["mean_net_change_per_window"][run] = (z["win_u"] - z["win_f"]).mean()
        extra["mean_initial_distance_screen_vs_first"][run] = float(np.nanmean(z["init_w"]))
        extra["mean_initial_distance_bound"][run] = float(np.nanmean(z["init_bound"]))
        ok = np.isfinite(z["init_w"])
        viol += int((z["init_w"][ok] > z["init_bound"][ok] + TOL).sum())
        n_windows += len(z["init_w"])
        add_check("records tested = records used by both replays", "screening",
                  f"{C['N_total']},{int(z['sc_m'].sum())},{int(z['fi_m'].sum())}",
                  C["N_total"] == int(z["sc_m"].sum()) == int(z["fi_m"].sum()))
    add_check("initial distance above D_K max(f/F, u/n)", "screening",
              f"{viol} of {n_windows}", viol == 0)

    with open(os.path.join(TABLES_DIR, "screening.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["category", "count_mean", "count_ci95_half", "share_percent_mean",
                     "share_percent_ci95_half", "share_denominator", "n_runs"])
        lines.append("Backward screening with exact records (counts are sums over all windows of a run)")
        lines.append(f"{'Record category':48s}{'Count per run':>26s}{'Share (%)':>22s}  of")
        for key, label, den in SCREEN_ROWS:
            sm, sh, j = core.mean_ci(list(shares[key].values()))
            if key == "u_in_n":
                wr.writerow([label, "", "", repr(sm), repr(sh), den, j])
                count_txt = "-"
            else:
                cm_, ch, _ = core.mean_ci(list(counts[key].values()))
                wr.writerow([label, repr(cm_), repr(ch), repr(sm), repr(sh), den, j])
                count_txt = fmt(cm_, ch, 1)
            share_txt = "100" if key == "N_total" else fmt(sm, sh, 3)
            lines.append(f"{label:48s}{count_txt:>26s}{share_txt:>22s}  {den}")
        lines.append(f"  runs: {len(runs)}")
        lines.append("")

    for k, d in extra.items():
        summarise("screening", k, list(d.values()), "")
    md = np.mean(list(counts["N_discard"].values()))
    mf = np.mean(list(counts["f"].values()))
    ANALYSIS.append(("screening", "later_share_of_discarded_percent_from_mean_counts",
                     repr(float(100 * (md - mf) / md)), "", len(runs), "percent"))


def table_final(lines, runs):
    run_ids = sorted(runs)
    WA, WF, DW = [], [], []
    B = np.zeros((len(run_ids), K))
    b = np.zeros((len(run_ids), K))
    max_excess = -np.inf
    same_init_diff = n_same = 0
    for i, run in enumerate(run_ids):
        z = runs[run]
        St, Sa, Sf = z["S_true"], z["S_screen"], z["S_first"]
        wa, wf = w_rows(Sa, St), w_rows(Sf, St)
        WA.append(wa.mean())
        WF.append(wf.mean())
        DW.append(wa.mean() - wf.mean())
        B[i] = (Sa - St).mean(axis=0)
        b[i] = (Sa - Sf).mean(axis=0)
        max_excess = max(max_excess, float((np.abs(wa - wf) - w_rows(Sa, Sf)).max()))
        same = (z["win_f"] == 0) & (z["win_u"] == 0) & (z["win_n_cut"] == 0) & (z["win_n_added"] == 0)
        n_same += int(same.sum())
        same_init_diff += int((np.abs(Sa[same] - Sf[same]).max(axis=1) > 0).sum()) if same.any() else 0
        add_run("final_bias", "w_screening", "", WA[-1], "normalised storage level", "", len(wa))
        add_run("final_bias", "w_first_record", "", WF[-1], "normalised storage level", "", len(wf))
        add_run("final_bias", "paired_difference", "", DW[-1], "normalised storage level")
        add_check("windows replayed", "final_bias", len(wa), len(wa) > 0)
        add_check("replayed estimate identical to the controller's", "final_bias",
                  f"{int(z['screen_equal'].sum())} of {len(wa)}", bool(z["screen_equal"].all()))
    BF = B - b
    add_check("|difference of errors| <= distance between the two estimates (max excess)",
              "final_bias", repr(max_excess), max_excess <= TOL)
    add_check("signed bin deviations sum to zero (max abs)", "final_bias",
              repr(float(max(np.abs(B.sum(1)).max(), np.abs(b.sum(1)).max()))),
              max(np.abs(B.sum(1)).max(), np.abs(b.sum(1)).max()) <= 1e-9)
    add_check("windows with identical initial entries but different final estimate", "final_bias",
              f"{same_init_diff} of {n_same}", same_init_diff == 0)

    Bm, bm = B.mean(axis=0), b.mean(axis=0)
    k_B = int(np.argmax(np.abs(Bm)))
    k_neg, k_pos = int(np.argmin(bm)), int(np.argmax(bm))
    k_star = int(np.argmax(np.abs(bm)))

    rows = [
        ("Wasserstein error with capacity screening", core.mean_ci(WA), "", 6),
        ("Wasserstein error with first-record initialisation", core.mean_ci(WF), "", 6),
        ("Paired difference, screening minus first-record", core.mean_ci(DW), "", 7),
        ("Signed error at the largest absolute mean bias (pp)", core.mean_ci(100 * B[:, k_B]), k_B + 1, 4),
        ("Most negative change (pp)", core.mean_ci(100 * b[:, k_neg]), k_neg + 1, 5),
        ("Most positive change (pp)", core.mean_ci(100 * b[:, k_pos]), k_pos + 1, 5),
    ]
    for key, k in (("signed_error_at_largest_bias", k_B), ("most_negative_change", k_neg),
                   ("most_positive_change", k_pos)):
        src = B if key.startswith("signed") else b
        for i, run in enumerate(run_ids):
            add_run("final_bias", key, f"bin{k + 1}", 100 * src[i, k], "percentage points")
    with open(os.path.join(TABLES_DIR, "final_bias.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["quantity", "mean", "ci95_half", "n_runs", "bin"])
        for label, (m, h, j), k, _ in rows:
            wr.writerow([label, repr(m), repr(h), j, k])
    lines.append("Effect of the capacity screening on the final distribution (exact records)")
    lines.append(f"{'Quantity':56s}{'Mean ± 95% CI half-width':>28s}{'Bin':>6s}")
    for label, (m, h, _), k, digits in rows:
        lines.append(f"{label:56s}{fmt(m, h, digits):>28s}{str(k) if k != '' else '-':>6s}")
    lines.append(f"  runs: {len(run_ids)}; bins are numbered 1..{K} from the lowest storage level")
    lines.append("")

    with open(os.path.join(TABLES_DIR, "bin_summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["bin", "level_from", "level_to",
                     "bias_screening_pp_mean", "bias_screening_pp_ci95_half",
                     "change_pp_mean", "change_pp_ci95_half",
                     "bias_first_record_pp_mean", "bias_first_record_pp_ci95_half", "selected_as"])
        for k in range(K):
            lo = max(0.0, (k - 0.5) / K)
            hi = 1.0 if k == K - 1 else (k + 0.5) / K
            tags = [name for name, kk in (("largest_abs_bias", k_B), ("most_negative_change", k_neg),
                                          ("most_positive_change", k_pos),
                                          ("largest_abs_change", k_star)) if kk == k]
            wr.writerow([k + 1, f"{lo:.5f}", f"{hi:.5f}"]
                        + [repr(x) for arr in (B, b, BF) for x in core.mean_ci(100 * arr[:, k])[:2]]
                        + ["|".join(tags)])
    with open(os.path.join(INTERMEDIATE_DIR, "bin_runs.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["bin", "bias_screening", "change", "bias_first_record"])
        for i, run in enumerate(run_ids):
            for k in range(K):
                wr.writerow([k + 1, repr(B[i, k]), repr(b[i, k]), repr(BF[i, k])])

    for name, k in (("largest_abs_change", k_star), ("largest_abs_bias", k_B)):
        ANALYSIS.append(("final_bias", f"bin_of_{name}", repr(float(k + 1)), "", len(run_ids), "bin number"))
        summarise("final_bias", f"change_at_bin_of_{name}", 100 * b[:, k], "percentage points")
        summarise("final_bias", f"bias_screening_at_bin_of_{name}", 100 * B[:, k], "percentage points")
        summarise("final_bias", f"bias_first_record_at_bin_of_{name}", 100 * BF[:, k], "percentage points")
    summarise("final_bias", "distance_between_the_two_estimates",
              [w_rows(runs[s]["S_screen"], runs[s]["S_first"]).mean() for s in run_ids],
              "normalised storage level")
    summarise("final_bias", "relative_paired_difference", [d / f_ for d, f_ in zip(DW, WF)], "ratio")
    summarise("final_bias", "sum_abs_bias_screening", 100 * np.abs(B).sum(axis=1), "percentage points")
    summarise("final_bias", "sum_abs_bias_first_record", 100 * np.abs(BF).sum(axis=1), "percentage points")


def run_summary():
    rows = []
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "*.json"))):
        with open(path) as f:
            rows.append(json.load(f))
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(TABLES_DIR, "run_summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, restval="")
        wr.writeheader()
        wr.writerows(rows)
    by_tag = defaultdict(list)
    for r in rows:
        by_tag[r["tag"]].append(r)
    for tag, rs in by_tag.items():
        for k in ("average_profit", "out_of_limit_frequency"):
            summarise("runs", f"{k}_{tag}", [r[k] for r in rs], "")


def main():
    global RESULTS_DIR, RAW_DIR, INTERMEDIATE_DIR, TABLES_DIR
    ap = argparse.ArgumentParser(description="Build the result tables")
    ap.add_argument("--base_tag", type=str, default="base")
    ap.add_argument("--noise_tag", type=str, default="noise0.1_corr1",
                    help="tag of the noisy-record runs, e.g. noise0.1_corr1")
    ap.add_argument("--results_dir", type=str, default=RESULTS_DIR,
                    help="directory holding raw/ and intermediate/; tables are written there")
    args = ap.parse_args()
    RESULTS_DIR = args.results_dir
    RAW_DIR = os.path.join(RESULTS_DIR, "raw")
    INTERMEDIATE_DIR = os.path.join(RESULTS_DIR, "intermediate")
    TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
    os.makedirs(TABLES_DIR, exist_ok=True)

    base = load_replays(args.base_tag)
    noise = load_replays(args.noise_tag)
    lines = []
    table_absence(lines, {int(h): float(v) for h, v in
                          zip(base["absence"]["hours"] - int(base["absence"]["n_warmup"]),
                              w_rows(base["absence"]["S_screen"], base["absence"]["S_true"]))}
                  if "absence" in base else {})
    columns = {}
    if "matching" in base:
        columns["baseline"] = {"run": base["matching"]}
    if noise:
        columns[args.noise_tag] = {"run": next(iter(noise.values()))}
    if columns:
        table_matching(lines, columns)
    if "screening" in base:
        table_screening(lines, {"screening": base["screening"]})
    if "final" in base:
        table_final(lines, {"final": base["final"]})
    for tag, runs in ((args.noise_tag, noise),):
        for run, z in runs.items():
            add_check("replayed estimate identical to the controller's", tag,
                      f"{int(z['screen_equal'].sum())} of {len(z['screen_equal'])}",
                      bool(z["screen_equal"].all()))
    run_summary()

    with open(os.path.join(RESULTS_DIR, "run_metrics.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["table", "row_key", "column_key", "value", "unit", "numerator", "denominator"])
        wr.writerows(RUN_ROWS)
    with open(os.path.join(TABLES_DIR, "checks.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["check", "scope", "value", "passed"])
        wr.writerows(CHECKS)
    with open(os.path.join(TABLES_DIR, "analysis.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["table", "quantity", "mean", "ci95_half", "n_runs", "unit"])
        wr.writerows(ANALYSIS)
    text = "\n".join(lines)
    with open(os.path.join(TABLES_DIR, "tables.txt"), "w") as f:
        f.write(text + "\n")
    print(text)
    failed = [c for c in CHECKS if not c[3]]
    print(f"checks: {len(CHECKS) - len(failed)} passed, {len(failed)} failed")
    for c in failed:
        print("  FAILED:", c[:3])


if __name__ == "__main__":
    main()
