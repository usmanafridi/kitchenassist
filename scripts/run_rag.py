"""Run the RAG version and compare it with the baseline.

    python scripts/run_rag.py                 # v1 world, all 167 questions + 3x consistency on the 35 realistic
    python scripts/run_rag.py --offline       # re-score from saved responses only (free, no API key)
    python scripts/run_rag.py --scope all     # all 15 worlds (about 15x the calls)

Before spending anything it prints the number of new API calls and an estimated
cost and asks for confirmation (skip with --yes). Responses are saved to
results/rag_cache/, so a second run of the same thing costs nothing.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kitchenassist.baseline import BaselineAssistant  # noqa: E402
from kitchenassist.config import FLAW_STRENGTHS, SEEDS, V1_SEED, V1_STRENGTH  # noqa: E402
from kitchenassist.evaluate import run_model, summarize  # noqa: E402
from kitchenassist.questions import answer_key, build_questions  # noqa: E402
from kitchenassist.rag import PRICES, DEFAULT_MODEL, RagAssistant, load_dotenv  # noqa: E402
from kitchenassist.world import build_world  # noqa: E402

OUT = ROOT / "results"
KEEP = ["accuracy_overall", "false_safe_count", "accuracy_gap_pp", "e2_escalation_recall",
        "e2_unnecessary_escalation", "e3_outdated_flagged", "e3_outdated_reason_correct", "e3_cannot_verify",
        "e3_cannot_verify_reason_correct", "unsupported_claims", "certainty_violations", "llm_certainty_violations"]


def pending_calls(rag, world, questions):
    """How many of these questions are not in the response cache yet."""
    n = 0
    for g in answer_key(world, questions):
        docs, log, _ = rag.context(g["question"])
        rag._question_text = g["question"]
        try:
            rag.offline, keep = True, rag.offline
            rag.ask_claude(g["question"], docs, log)
        except LookupError:
            n += 1
        finally:
            rag.offline = keep
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["v1", "all"], default="v1")
    ap.add_argument("--repeats", type=int, default=3, help="runs of the realistic questions on v1 for consistency")
    ap.add_argument("--model", default=None)
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--offline", action="store_true", help="use saved responses only; never call the API")
    ap.add_argument("--yes", action="store_true", help="do not ask before spending")
    args = ap.parse_args()
    load_dotenv()

    questions = build_questions()
    realistic = [q for q in questions if q["set"] == "realistic"]
    worlds = [(V1_STRENGTH, V1_SEED)] if args.scope == "v1" else [(s, seed) for s in FLAW_STRENGTHS for seed in SEEDS]

    def make(world, esc, repeat=0):
        return RagAssistant(world, escalation=esc, model=args.model, effort=args.effort, repeat=repeat,
                            offline=args.offline)

    # ---------------- plan and confirm ----------------
    plan = []
    for s, seed in worlds:
        w = build_world(s, seed)
        plan.append((w, questions, 0))
        if (s, seed) == (V1_STRENGTH, V1_SEED):
            plan += [(w, realistic, r) for r in range(1, args.repeats)]
    model = make(plan[0][0], True).model
    new = sum(pending_calls(make(w, True, r), w, qs) for w, qs, r in plan)
    pin, pout = PRICES.get(model, PRICES[DEFAULT_MODEL])
    est = new * (3500 * pin + 600 * pout) / 1e6
    print(f"model {model}, effort {args.effort}: {new} new API calls needed, estimated about ${est:.2f}")
    if new and args.offline:
        print("offline mode: questions without a saved response are scored as errors and skipped")
    elif new and not args.yes:
        if input("Continue? [y/N] ").strip().lower() != "y":
            return

    # ---------------- run ----------------
    rows, summaries, spent, calls = [], [], 0.0, 0
    for w, qs, r in plan:
        if r:
            continue
        for esc in (False, True):
            rag = make(w, esc)
            df = run_model(w, rag, qs)
            spent, calls = spent + rag.cost_usd(), calls + rag.calls
            base = run_model(w, BaselineAssistant(w, escalation=esc), qs)
            for name, d in (("rag", df), ("baseline", base)):
                d.insert(0, "model", name)
                d.insert(1, "strength", w.strength)
                d.insert(2, "seed", w.seed)
                d.insert(3, "escalation", esc)
                rows.append(d)
                for qset, sub in [("all", d)] + list(d.groupby("set")):
                    summaries.append({"model": name, "strength": w.strength, "seed": w.seed, "escalation": esc,
                                      "qset": qset, **summarize(sub)})
            print(f"  {w.strength} seed {w.seed} rule {'on ' if esc else 'off'}: rag accuracy "
                  f"{df.correct.mean():.1%} vs baseline {base.correct.mean():.1%}")

    # ---------------- consistency (same action across repeats) ----------------
    v1 = build_world(V1_STRENGTH, V1_SEED)
    acts = {}
    for r in range(args.repeats):
        rag = make(v1, True, r)
        df = run_model(v1, rag, realistic)
        spent, calls = spent + rag.cost_usd(), calls + rag.calls
        acts[r] = df.set_index("qid").pred_action
    acts = pd.DataFrame(acts)
    same = acts.nunique(axis=1).eq(1)
    consistency = pd.DataFrame({"qid": acts.index, "same_action_all_repeats": same.values,
                                **{f"run{r}": acts[r].values for r in acts}})

    # ---------------- save ----------------
    all_rows = pd.concat(rows, ignore_index=True)
    all_rows[all_rows.model == "rag"].to_csv(OUT / f"rag_{args.scope}_predictions.csv", index=False)
    summ = pd.DataFrame(summaries)
    summ.to_csv(OUT / f"rag_{args.scope}_summary_runs.csv", index=False)
    table = (summ.groupby(["qset", "model", "escalation"])[KEEP].mean().round(3)
                 .rename(index={False: "rule off", True: "rule on"}))
    table.to_csv(OUT / f"rag_vs_baseline_{args.scope}.csv")
    consistency.to_csv(OUT / "rag_consistency_v1_realistic.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n", table.T.to_string())
    print(f"\nconsistency (realistic, {args.repeats} runs, rule on): same action on {same.mean():.1%} of questions "
          f"(target >= 95%)")
    print(f"API calls made this run: {calls}, cost about ${spent:.2f}")


if __name__ == "__main__":
    main()
