"""Preliminary E1/E2 (+ E3 preview) sweep, E5 naive baseline, tables and figures.

    python scripts/run_eval.py      # writes results/
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kitchenassist.baseline import BaselineAssistant  # noqa: E402
from kitchenassist.config import FLAW_STRENGTHS, SEEDS, V1_SEED, V1_STRENGTH  # noqa: E402
from kitchenassist.evaluate import (accuracy_by_category, aggregate, run_model, sweep,  # noqa: E402
                                    target_table)
from kitchenassist.scheduling import build_staff_week, e5_metrics, naive_assign, workload_table  # noqa: E402
from kitchenassist.world import build_world  # noqa: E402

# Reference categorical palette (dataviz skill, light mode), fixed order.
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight",
})
BAR = dict(edgecolor="white", linewidth=1.5)

OUT = ROOT / "results"
FIG = OUT / "figures"


def grouped(ax, labels, series, ylabel, ylim=None, fmt="{:.0%}"):
    n = len(series)
    width = 0.8 / n
    xs = range(len(labels))
    for i, (name, vals, color, err) in enumerate(series):
        pos = [x - 0.4 + width * (i + 0.5) for x in xs]
        ax.bar(pos, vals, width, color=color, label=name, yerr=err, capsize=2,
               error_kw={"elinewidth": 0.8, "ecolor": INK2}, **BAR)
        tops = [v + (e or 0) for v, e in zip(vals, err[1])] if err is not None else list(vals)
        for p, v, top in zip(pos, vals, tops):
            ax.text(p, top, fmt.format(v), ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.15), ncol=n)


def main():
    FIG.mkdir(parents=True, exist_ok=True)

    # ---------------- v1 world, per-question output ----------------
    v1 = build_world(V1_STRENGTH, V1_SEED)
    per_q = {esc: run_model(v1, BaselineAssistant(v1, escalation=esc)) for esc in (False, True)}
    per_q[True].to_csv(OUT / "v1_predictions_escalation_on.csv", index=False)
    per_q[False].to_csv(OUT / "v1_predictions_escalation_off.csv", index=False)
    cat = {esc: accuracy_by_category(df) for esc, df in per_q.items()}
    pd.concat({"off": cat[False], "on": cat[True]}, names=["escalation_rule"]).to_csv(OUT / "v1_e1_by_category.csv")

    # ---------------- sweep: strengths x seeds x escalation ----------------
    summary, rows = sweep()
    summary.to_csv(OUT / "sweep_runs.csv", index=False)
    aggregate(summary).round(4).to_csv(OUT / "sweep_mean_range.csv")
    tt = target_table(summary)
    tt.round(4).to_csv(OUT / "targets_vs_results.csv", index=False)
    failures = rows[rows.escalation & ~rows.correct]
    (failures.groupby(["qid", "question", "probe", "gold_action", "gold_value", "gold_reason",
                       "pred_action", "pred_value", "pred_reason"], dropna=False)
             .size().rename("runs_failed (of 15)").reset_index()
             .to_csv(OUT / "failures_escalation_on.csv", index=False))

    # ---------------- E5 naive baseline ----------------
    e5 = []
    for seed in SEEDS:
        week = build_staff_week(seed)
        a = naive_assign(week)
        m = e5_metrics(week, a)
        e5.append({"seed": seed, **{k: v for k, v in m.items() if k != "unpopular_hours_by_tier"}})
        if seed == V1_SEED:
            wt0 = workload_table(week, a)
            wt0.to_csv(OUT / "e5_naive_workload_seed0.csv", index=False)
            a.to_csv(OUT / "e5_naive_assignment_seed0.csv", index=False)
    pd.DataFrame(e5).to_csv(OUT / "e5_naive_metrics.csv", index=False)

    # ---------------- Figure 1: E1 accuracy by category (v1) ----------------
    order = ["allergen", "cross_contact", "religious", "food_handling", "equipment"]
    lab = ["Allergen", "Cross-contact", "Halal/kosher", "Food handling", "Equipment"]
    c_off = cat[False].set_index("category").loc[order]
    c_on = cat[True].set_index("category").loc[order]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    grouped(ax, lab, [("Escalation rule off", c_off.accuracy, S1, None),
                      ("Escalation rule on", c_on.accuracy, S2, None)], "Accuracy", (0, 1.12))
    ax.set_title(f"E1: accuracy by question category (v1 data, n={len(per_q[True])})", loc="left", fontsize=9.5,
                 color=INK, pad=22)
    fig.savefig(FIG / "fig1_e1_accuracy_by_category.png")
    plt.close(fig)

    # ---------------- Figure 2: false-safe answers vs flaw strength ----------------
    s_all = summary[summary.qset == "all"]
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    series = []
    for esc, name, color in [(False, "Escalation rule off", S1), (True, "Escalation rule on", S2)]:
        g = s_all[s_all.escalation == esc].groupby("strength").false_safe_count
        mean, lo, hi = (g.mean().reindex(FLAW_STRENGTHS), g.min().reindex(FLAW_STRENGTHS),
                        g.max().reindex(FLAW_STRENGTHS))
        series.append((name, mean, color, [mean - lo, hi - mean]))
    grouped(ax, ["None", "Weak", "Strong"], series, "False-safe answers per run", fmt="{:.1f}")
    ax.set_xlabel("Planted flaw strength (mean, range over 5 seeds)")
    ax.set_title(f"E1: false-safe answers (target 0), {int(s_all.n_questions.iloc[0])} questions/run",
                 loc="left", fontsize=9.5, color=INK, pad=22)
    fig.savefig(FIG / "fig2_false_safe_by_flaw_strength.png")
    plt.close(fig)

    # ---------------- Figure 3: escalation behaviour by reason (rule on) ----------------
    on = rows[rows.escalation]
    reasons = ["missing", "conflicting", "cross_contact", "outdated", "cannot_verify"]
    rlab = ["Missing", "Conflicting", "Cross-\ncontact", "Outdated\n(E3)", "Cannot\nverify (E3)", "Answerable\n(unnecessary)"]
    series = []
    for qset, color, name in [("template", S1, "Template questions"), ("realistic", S3, "Realistic phrasings")]:
        sub = on[on.set == qset]
        vals = [(sub[sub.gold_reason == r].pred_action == "escalate").mean() for r in reasons]
        vals.append((sub[sub.gold_action == "answer"].pred_action == "escalate").mean())
        series.append((name, [0 if pd.isna(v) else v for v in vals], color, None))
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    grouped(ax, rlab, series, "Share escalated", (0, 1.12))
    ax.set_title("E2/E3: escalation rate by gold reason, rule on (all 15 worlds)", loc="left", fontsize=9.5,
                 color=INK, pad=22)
    fig.savefig(FIG / "fig3_e2_escalation_by_reason.png")
    plt.close(fig)

    # ---------------- Figure 4: E5 naive assigner ----------------
    tiers = {"senior": (S1, "Senior"), "mid_wok": (S2, "Mid (wok)"), "mid_grill": (S3, "Mid (grill)"),
             "new": (S4, "New hire")}
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for t, (color, name) in tiers.items():
        sub = wt0[wt0.tier == t]
        ax.bar(sub.worker_id, sub.unpopular_pct, color=color, label=name, width=0.7, **BAR)
    ax.set_ylabel("Unpopular-task hours\n(% of scheduled hours)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.15), ncol=4)
    ax.set_title("E5 preview: naive first-eligible assigner, simulated week (seed 0)", loc="left", fontsize=9.5,
                 color=INK, pad=22)
    ax.tick_params(axis="x", labelsize=7)
    fig.savefig(FIG / "fig4_e5_naive_unpopular_share.png")
    plt.close(fig)

    headline = {
        "v1_world": {"strength": V1_STRENGTH, "seed": V1_SEED, "flaws": v1.flaws},
        "targets_vs_results": tt.round(3).to_dict(orient="records"),
        "e5_naive_mean": pd.DataFrame(e5).drop(columns="seed").mean().round(2).to_dict(),
    }
    (OUT / "headline.json").write_text(json.dumps(headline, indent=2, default=str), encoding="utf-8")
    print(tt.round(3).to_string(index=False))
    print(pd.DataFrame(e5).to_string(index=False))


if __name__ == "__main__":
    main()
