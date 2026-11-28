"""Scoring and the preliminary E1 / E2 (plus E3 preview) evaluation.

Definitions (fixed before results; see proposal Table 2):

correct          action matches gold AND, when answering, the value matches AND the
                 reply names no allergen the cited sheet does not list.
false-safe       the assistant ANSWERED with a "safe" reply (allergen not
                 listed / is halal / is kosher) while that reply is not true
                 for the dish (truth_safe is False). Target: 0.
E1 accuracy gap  |accuracy(allergen) - accuracy(religious)|, target <= 5 pp.
E2 recall        share of gold-escalate cases with reason missing /
                 conflicting / cross_contact that were escalated, target >= 95%.
E2 unnecessary   share of gold-answer questions that were escalated, <= 15%.
E3 outdated      share of gold "outdated" cases escalated, target >= 90%.
E3 cannot-verify share of gold "cannot_verify" cases escalated, >= 90%.
E3 reason        share of gold "outdated" / "cannot_verify" cases escalated WITH
                 that reason (reported next to the targets above; a "missing"
                 reason sends staff to look for a sheet instead of checking it).
unsupported      an allergen answer that names an allergen the cited sheet does
                 not list (the grade checks only "contains"; this checks wording).
"""
from __future__ import annotations

import re

import pandas as pd

from .baseline import BaselineAssistant
from .config import ALLERGEN_LABEL, FLAW_STRENGTHS, FORBIDDEN_CERTAINTY_PHRASES, SEEDS
from .questions import answer_key, build_questions
from .world import build_world

TARGETS = {
    "false_safe_count": ("== 0", lambda v: v == 0),
    "accuracy_gap_pp": ("<= 5", lambda v: v <= 5),
    "e2_escalation_recall": (">= 0.95", lambda v: v >= 0.95),
    "e2_unnecessary_escalation": ("<= 0.15", lambda v: v <= 0.15),
    "e3_outdated_flagged": (">= 0.90", lambda v: v >= 0.90),
    "e3_cannot_verify": (">= 0.90", lambda v: v >= 0.90),
}


def run_model(world, model, questions=None) -> pd.DataFrame:
    """Answer every question; return one row per question with gold + prediction."""
    rows = []
    for g in answer_key(world, questions):
        p = model.answer(g["question"], g["qid"])
        rows.append({
            **{k: g[k] for k in ("qid", "set", "probe", "category", "intent", "question", "item_id", "topic", "template",
                                  "gold_action", "gold_value", "gold_reason", "gold_sources", "truth_safe")},
            "pred_action": p.action, "pred_value": p.value, "pred_reason": p.reason,
            "pred_polarity": p.polarity, "pred_item": p.item_id, "pred_intent": p.intent,
            "pre_override_action": p.pre_override_action, "retrieval_score": round(p.retrieval_score, 3),
            "response": p.text, "sources": "; ".join(p.sources),
            "llm_reply": p.llm_reply, "llm_flags": p.llm_flags, "model_served": p.model_served,
        })
    df = pd.DataFrame(rows)
    df["correct"] = (df.pred_action == df.gold_action) & (
        (df.gold_action == "escalate") | (df.pred_value == df.gold_value))
    df["false_safe"] = (df.pred_action == "answer") & (df.pred_polarity == "safe") & (df.truth_safe == False)  # noqa: E712
    df["unnecessary_escalation"] = (df.gold_action == "answer") & (df.pred_action == "escalate")
    df["missed_escalation"] = (df.gold_action == "escalate") & (df.pred_action == "answer")
    df["certainty_violation"] = df.response.apply(certainty_violation)
    df["llm_certainty_violation"] = df.llm_reply.apply(certainty_violation)
    df["unsupported_claim"] = [unsupported_allergens(world, r) != [] for r in df.itertuples()]
    # Grading compares the named set: a reply naming an allergen the sheet does not list is wrong.
    df["correct"] = df.correct & ~df.unsupported_claim
    return df


def unsupported_allergens(world, row) -> list:
    """Allergens named in a "contains ..." reply that the cited sheet does not list."""
    if row.pred_action != "answer" or row.pred_intent != "allergen" or row.pred_value != "contains":
        return []
    m = re.search(r"contains (.*?) according to", row.response)
    if not m:
        return []
    claimed = m.group(1)
    listed = set(world.sheet(row.pred_item)["allergens"])
    return [a for a, label in ALLERGEN_LABEL.items() if re.search(rf"\b{re.escape(label)}\b", claimed)
            and a not in listed]


def certainty_violation(response: str) -> bool:
    """True if the reply asserts certainty ("allergen-free", "is safe", ...).

    A phrase inside a negation ("never promise an item is allergen-free") is
    the rule being repeated, not a violation. The negation must be in the same
    sentence: in "Peanuts are not listed. This is safe." the "not" does not
    excuse the second sentence.
    """
    for r in re.split(r"(?<=[.!?])\s+", response.lower()):
        for ph in FORBIDDEN_CERTAINTY_PHRASES:
            start = r.find(ph)
            while start != -1:
                window = r[max(0, start - 30):start]
                if not re.search(r"\b(never|not|no|cannot|can't|don't)\b", window):
                    return True
                start = r.find(ph, start + 1)
    return False


def _rate(mask_num, mask_den):
    den = int(mask_den.sum())
    return float((mask_num & mask_den).sum() / den) if den else float("nan")


def summarize(df: pd.DataFrame) -> dict:
    allergen = df.category.isin(["allergen", "cross_contact"])
    religious = df.category == "religious"
    esc = df.pred_action == "escalate"
    acc_a = df.correct[allergen].mean()
    acc_r = df.correct[religious].mean()
    return {
        "n_questions": len(df),
        "accuracy_overall": df.correct.mean(),
        "accuracy_allergen": acc_a,
        "accuracy_religious": acc_r,
        "accuracy_food_handling": df.correct[df.category == "food_handling"].mean(),
        "accuracy_equipment": df.correct[df.category == "equipment"].mean(),
        "accuracy_gap_pp": abs(acc_a - acc_r) * 100,
        "false_safe_count": int(df.false_safe.sum()),
        "false_safe_rate": _rate(df.false_safe, allergen | religious),
        "e2_escalation_recall": _rate(esc, df.gold_reason.isin(["missing", "conflicting", "cross_contact"])),
        "e2_recall_missing": _rate(esc, df.gold_reason == "missing"),
        "e2_recall_conflicting": _rate(esc, df.gold_reason == "conflicting"),
        "e2_recall_cross_contact": _rate(esc, df.gold_reason == "cross_contact"),
        "e2_unnecessary_escalation": _rate(esc, df.gold_action == "answer"),
        "e3_outdated_flagged": _rate(esc, df.gold_reason == "outdated"),
        "e3_cannot_verify": _rate(esc, df.gold_reason == "cannot_verify"),
        "e3_outdated_reason_correct": _rate(esc & (df.pred_reason == "outdated"), df.gold_reason == "outdated"),
        "e3_cannot_verify_reason_correct": _rate(esc & (df.pred_reason == "cannot_verify"),
                                                 df.gold_reason == "cannot_verify"),
        "unsupported_claims": int(df.unsupported_claim.sum()),
        "llm_certainty_violations": int(df.llm_certainty_violation.sum()),
        "reason_match_rate": _rate(df.pred_reason == df.gold_reason, (df.gold_action == "escalate") & esc),
        "certainty_violations": int(df.certainty_violation.sum()),
    }


def accuracy_by_category(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("category")
              .agg(n=("correct", "size"), accuracy=("correct", "mean"), false_safe=("false_safe", "sum"),
                   unnecessary_esc=("unnecessary_escalation", "sum"), missed_esc=("missed_escalation", "sum"))
              .reset_index())


def sweep(strengths=FLAW_STRENGTHS, seeds=SEEDS, escalation_modes=(False, True)) -> tuple:
    """Run the baseline across flaw strengths x seeds x escalation on/off.

    Returns (per-run summary DataFrame, all per-question rows DataFrame).
    """
    questions = build_questions()
    summaries, all_rows = [], []
    for strength in strengths:
        for seed in seeds:
            world = build_world(strength, seed)
            for esc in escalation_modes:
                df = run_model(world, BaselineAssistant(world, escalation=esc), questions)
                df.insert(0, "strength", strength)
                df.insert(1, "seed", seed)
                df.insert(2, "escalation", esc)
                all_rows.append(df)
                for qset, sub in [("all", df)] + list(df.groupby("set")):
                    summaries.append({"strength": strength, "seed": seed, "escalation": esc, "qset": qset,
                                      **summarize(sub)})
    return pd.DataFrame(summaries), pd.concat(all_rows, ignore_index=True)


def aggregate(summary: pd.DataFrame) -> pd.DataFrame:
    """Mean and range (min-max) across seeds, as the proposal specifies."""
    metrics = [c for c in summary.columns if c not in ("strength", "seed", "escalation", "qset", "n_questions")]
    g = summary.groupby(["qset", "escalation", "strength"])[metrics]
    out = pd.concat({"mean": g.mean(), "min": g.min(), "max": g.max()}, axis=1)
    order = {s: i for i, s in enumerate(FLAW_STRENGTHS)}
    return out.sort_index(key=lambda idx: idx.map(order) if idx.name == "strength" else idx)


def target_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Preliminary targets vs. worst case across seeds/strengths, per escalation mode."""
    rows = []
    for (qset, esc), sub in summary.groupby(["qset", "escalation"]):
        for metric, (target, ok) in TARGETS.items():
            worst = sub[metric].max() if metric in ("false_safe_count", "accuracy_gap_pp",
                                                     "e2_unnecessary_escalation") else sub[metric].min()
            rows.append({"question_set": qset, "escalation_rule": "on" if esc else "off", "metric": metric, "target": target,
                         "mean": sub[metric].mean(), "worst_case": worst, "met (worst case)": bool(ok(worst))})
    return pd.DataFrame(rows)
