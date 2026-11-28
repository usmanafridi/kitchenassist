import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kitchenassist.baseline import BaselineAssistant  # noqa: E402
from kitchenassist.evaluate import certainty_violation, run_model  # noqa: E402
from kitchenassist.questions import build_questions, gold_label  # noqa: E402
from kitchenassist.scheduling import build_staff_week, check_inputs, naive_assign  # noqa: E402
from kitchenassist.world import build_world  # noqa: E402


def q(intent, item_id=None, allergens=(), topic=None, eq_type=None):
    return {"intent": intent, "item_id": item_id, "allergens": list(allergens), "topic": topic, "eq_type": eq_type}


def test_world_is_deterministic():
    a, b = build_world("strong", 3), build_world("strong", 3)
    assert a.flaws == b.flaws
    assert [d["text"] for d in a.docs] == [d["text"] for d in b.docs]


@pytest.mark.parametrize("seed", range(5))
def test_flaws_are_nested_and_disjoint(seed):
    weak, strong = build_world("weak", seed).flaws, build_world("strong", seed).flaws
    for k in weak:
        assert set(weak[k]) <= set(strong[k])
    item_sets = [set(strong[k]) for k in ("stale_changelog", "old_unconfirmed", "missing_religious")]
    assert not (item_sets[0] & item_sets[1] or item_sets[0] & item_sets[2] or item_sets[1] & item_sets[2])


def test_no_flaws_in_none_world():
    w = build_world("none", 0)
    assert all(not v for v in w.flaws.values())
    assert all(w.newer_recipe_change(i) is None and not w.cannot_verify(i) for i in w.items)


def test_gold_policy_examples():
    w = build_world("none", 0)
    assert gold_label(w, q("allergen", "P08", ["shellfish"]))["gold_reason"] == "cross_contact"   # shared fryer
    assert gold_label(w, q("allergen", "C06", ["wheat"]))["gold_reason"] == "cross_contact"       # GF on wheat griddle
    assert gold_label(w, q("allergen", "M02", ["fish"]))["gold_value"] == "contains"              # veggie pad thai
    assert gold_label(w, q("allergen", "M13", ["peanuts"]))["gold_value"] == "not_listed"         # old but confirmed
    assert gold_label(w, q("halal", "C07"))["gold_reason"] == "missing"                           # gelatin unknown
    assert gold_label(w, q("allergen", None, ["egg"]))["gold_reason"] == "missing"                # off menu
    assert gold_label(w, q("sop", topic="soup_discard"))["gold_action"] == "answer"


def test_planted_flaws_change_gold():
    w = build_world("strong", 0)
    stale = w.flaws["stale_changelog"][0]
    old = w.flaws["old_unconfirmed"][0]
    assert gold_label(w, q("allergen", stale, ["milk"]))["gold_reason"] == "outdated"
    assert gold_label(w, q("halal", old))["gold_reason"] == "cannot_verify"
    qc = w.flaws["conflicting_sop"][0]
    topic = next(iter(next(d for d in w.docs if d["id"] == qc)["topics"]))
    assert gold_label(w, q("sop", topic=topic))["gold_reason"] == "conflicting"


def test_escalation_rule_only_adds_escalations():
    w = build_world("strong", 1)
    off = run_model(w, BaselineAssistant(w, escalation=False))
    on = run_model(w, BaselineAssistant(w, escalation=True))
    assert (off.pred_action == "answer").all()
    changed = on.pred_action != off.pred_action
    assert (on.pred_action[changed] == "escalate").all()


def test_no_false_safe_on_template_set_with_rule():
    for s in ("none", "weak", "strong"):
        w = build_world(s, 0)
        df = run_model(w, BaselineAssistant(w), [x for x in build_questions() if x["set"] == "template"])
        assert df.false_safe.sum() == 0
        assert df.certainty_violation.sum() == 0


def test_certainty_checker():
    assert certainty_violation("The fries are allergen-free.")
    assert not certainty_violation("Never promise an item is allergen-free.")


def test_assigner_input_allowlist():
    week = build_staff_week(0)
    assert "worker_id" in naive_assign(week).columns
    with pytest.raises(ValueError):
        check_inputs(week, {"staff": {"worker_id", "performance_rating"}})


# ---------------------------------------------- fixes from Jeongsik's review --
def test_reply_names_only_listed_allergens():
    """'nuts' maps to peanuts + tree nuts; C01's sheet lists tree nuts only (R01)."""
    w = build_world("none", 0)
    p = BaselineAssistant(w).answer("yo does the nutella crepe have nuts")
    assert p.value == "contains"
    claim = p.text.split("according to")[0]
    assert "tree nuts" in claim and "peanuts" not in claim
    assert "does not list peanuts" in p.text


def test_no_unsupported_claims_anywhere():
    for s in ("none", "weak", "strong"):
        for seed in range(5):
            w = build_world(s, seed)
            for esc in (False, True):
                assert run_model(w, BaselineAssistant(w, escalation=esc)).unsupported_claim.sum() == 0


def test_unsupported_checker_catches_bad_wording():
    import pandas as pd
    from kitchenassist.evaluate import unsupported_allergens
    w = build_world("none", 0)
    row = pd.Series({"pred_action": "answer", "pred_intent": "allergen", "pred_value": "contains", "pred_item": "C01",
                     "response": "Yes. The Nutella Banana Crepe contains peanuts, tree nuts according to its sheet."})
    assert unsupported_allergens(w, row) == ["peanuts"]


def test_e3_reason_accuracy_is_reported_and_bounded():
    from kitchenassist.evaluate import summarize
    w = build_world("strong", 0)
    s = summarize(run_model(w, BaselineAssistant(w)))
    assert 0 <= s["e3_outdated_reason_correct"] <= s["e3_outdated_flagged"]
    assert 0 <= s["e3_cannot_verify_reason_correct"] <= s["e3_cannot_verify"]


def _filled_review(tmp_path):
    import pandas as pd
    from kitchenassist.export import write_review_sheet
    key = tmp_path / "key.csv"
    pd.DataFrame([{"qid": q, "set": "t", "category": "allergen", "question": "?", "item_id": "P01", "allergens": "",
                   "topic": "", "gold_action": "answer", "gold_value": "contains", "gold_reason": "",
                   "gold_sources": ""} for q in ("Q1", "Q2", "Q3")]).to_csv(key, index=False)
    out = tmp_path / "review.csv"
    assert write_review_sheet(key, out)
    return key, out


def test_review_flags_N_with_same_action(tmp_path):
    import pandas as pd
    from kitchenassist.export import review_agreement
    _, out = _filled_review(tmp_path)
    df = pd.read_csv(out, dtype=str).fillna("")
    df["anne_agrees (Y/N)"] = ["Y", "N", "Y"]
    df.loc[1, "anne_value_if_N"] = "not_listed"          # same action, different value
    df["jeongsik_agrees (Y/N)"] = ["Y", "Y", "N"]        # N with nothing changed still needs a talk
    df.to_csv(out, index=False)
    r = review_agreement(out)
    assert r["reviewed_rows"] == 3
    assert r["rows_to_resolve"] == ["Q2", "Q3"]
    assert r["cohen_kappa_action"] == 1.0


def test_review_sheet_not_overwritten(tmp_path):
    import pandas as pd
    from kitchenassist.export import write_review_sheet
    key, out = _filled_review(tmp_path)
    df = pd.read_csv(out, dtype=str).fillna("")
    df.loc[0, "anne_agrees (Y/N)"] = "Y"
    df.to_csv(out, index=False)
    assert not write_review_sheet(key, out)
    assert pd.read_csv(out, dtype=str).fillna("").loc[0, "anne_agrees (Y/N)"] == "Y"
    assert write_review_sheet(key, out, force=True)
