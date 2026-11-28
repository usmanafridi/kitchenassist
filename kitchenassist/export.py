"""Write a world (documents, ground truth, questions, answer key, E5 week) to disk,
and support the two-person answer-key review."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import ALLERGEN_LABEL
from .questions import answer_key, build_questions
from .scheduling import build_staff_week


def write_world(world, out_dir: Path) -> None:
    out = Path(out_dir)
    (out / "documents").mkdir(parents=True, exist_ok=True)

    # Documents the assistant may read (one Markdown file per document)
    for d in world.docs:
        (out / "documents" / f"{d['id']}.md").write_text(
            f"# {d['title']}\n\n_id: {d['id']} | version: {d['version']} | last updated: {d['last_updated']}_\n\n"
            + d["text"].replace("\n", "\n\n") + "\n", encoding="utf-8")

    sheets = []
    for it in world.items.values():
        sh = it["sheet"]
        sheets.append({"item_id": it["id"], "name": it["name"], "venue": it["venue"],
                       "aliases": "; ".join(it["aliases"]), "version": sh["version"],
                       "last_updated": sh["last_updated"], "sheet_age_days": world.sheet_age_days(it["id"]),
                       "ingredients": "; ".join(t for t, _ in sh["ingredients"]),
                       "allergens_listed": "; ".join(ALLERGEN_LABEL[a] for a in sh["allergens"]),
                       "halal": sh["halal"], "kosher": sh["kosher"], "equipment": "; ".join(it["equipment"])})
    pd.DataFrame(sheets).to_csv(out / "ingredient_sheets.csv", index=False)

    # Ground truth: graders only. The assistant never reads this file.
    truth = [{"item_id": it["id"], "name": it["name"],
              "true_ingredients": "; ".join(t for t, _ in it["truth_ingredients"]),
              "true_allergens": "; ".join(ALLERGEN_LABEL[a] for a in it["truth_allergens"]),
              "true_halal": it["truth_halal"], "true_kosher": it["truth_kosher"]}
             for it in world.items.values()]
    pd.DataFrame(truth).to_csv(out / "GROUND_TRUTH_graders_only.csv", index=False)

    pd.DataFrame(world.changelog).to_csv(out / "change_log.csv", index=False)
    pd.DataFrame([{"equipment_id": k, **v} for k, v in world.equipment.items()]).to_csv(out / "equipment.csv", index=False)
    sops = [{"doc_id": d["id"], "kind": d["kind"], "title": d["title"], "version": d["version"],
             "last_updated": d["last_updated"], "topic": t, "value": v}
            for d in world.sop_docs() for t, v in d["topics"].items()]
    pd.DataFrame(sops).to_csv(out / "sop_rules.csv", index=False)
    (out / "planted_flaws.json").write_text(json.dumps(
        {"strength": world.strength, "seed": world.seed, "eval_date": str(world.eval_date), **world.flaws},
        indent=2), encoding="utf-8")

    key = pd.DataFrame(answer_key(world, build_questions()))
    key["allergens"] = key.allergens.apply(lambda a: "; ".join(a))
    key.to_csv(out / "answer_key.csv", index=False)

    week = build_staff_week(world.seed)
    for name, df in week.items():
        df.to_csv(out / f"e5_{name}.csv", index=False)


# ------------------------------------------------------------ review flow --
REVIEW_COLS = ["qid", "set", "category", "question", "item_id", "allergens", "topic",
               "gold_action", "gold_value", "gold_reason", "gold_sources"]


REVIEWERS = ("anne", "jeongsik")


def review_started(review_csv: Path) -> bool:
    """True if any reviewer has already typed something into the sheet."""
    if not Path(review_csv).exists():
        return False
    df = pd.read_csv(review_csv, dtype=str).fillna("")
    cols = [c for c in df.columns if c.startswith(REVIEWERS) or c.startswith("resolved") or c.startswith("resolution")]
    return bool((df[cols].apply(lambda s: s.str.strip()) != "").any().any())


def write_review_sheet(answer_key_csv: Path, out_csv: Path, force: bool = False) -> bool:
    """Blank columns for two independent reviewers (Anne, Jeongsik).

    Refuses to overwrite a sheet a reviewer has started filling in, unless
    force=True. Returns True if the sheet was written.
    """
    if not force and review_started(out_csv):
        print(f"kept {out_csv}: reviewers have started filling it in (use --force-review to overwrite)")
        return False
    key = pd.read_csv(answer_key_csv)
    sheet = key[REVIEW_COLS].copy()
    for r in REVIEWERS:
        sheet[f"{r}_agrees (Y/N)"] = ""
        sheet[f"{r}_action_if_N"] = ""
        sheet[f"{r}_value_if_N"] = ""
        sheet[f"{r}_reason_if_N"] = ""
        sheet[f"{r}_note"] = ""
    sheet["resolved_action"] = ""
    sheet["resolution_note"] = ""
    sheet.to_csv(out_csv, index=False)
    return True


def cohen_kappa(a: list, b: list) -> float:
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def review_agreement(review_csv: Path) -> dict:
    """After both reviewers fill the sheet: agreement, Cohen's kappa, and the
    list of rows that need a resolution meeting.

    A reviewer's label is the full (action, value, reason). "Y" means the gold
    label; "N" means gold with any *_if_N column the reviewer filled replacing
    that part. Any row with an N, or where the two labels differ, goes to
    rows_to_resolve, so an N that keeps the action but changes the value or
    reason is never dropped.
    """
    df = pd.read_csv(review_csv, dtype=str).fillna("")

    def label(row, r):
        gold = (row.gold_action, row.gold_value, row.gold_reason)
        if row[f"{r}_agrees (Y/N)"].strip().upper() == "Y":
            return gold
        new = tuple(row.get(f"{r}_{part}_if_N", "").strip().lower() for part in ("action", "value", "reason"))
        return tuple(n or g for n, g in zip(new, gold))

    def said_no(row, r):
        return row[f"{r}_agrees (Y/N)"].strip().upper() != "Y"

    done = df[(df["anne_agrees (Y/N)"].str.strip() != "") & (df["jeongsik_agrees (Y/N)"].str.strip() != "")]
    if done.empty:
        return {"reviewed_rows": 0}
    recs = done.to_dict("records")
    a = [label(pd.Series(r), "anne") for r in recs]
    b = [label(pd.Series(r), "jeongsik") for r in recs]
    resolve = [r["qid"] for r, x, y in zip(recs, a, b)
               if x != y or said_no(pd.Series(r), "anne") or said_no(pd.Series(r), "jeongsik")]
    return {"reviewed_rows": len(done),
            "reviewer_agreement": sum(x == y for x, y in zip(a, b)) / len(done),
            "cohen_kappa_action": cohen_kappa([x[0] for x in a], [y[0] for y in b]),
            "cohen_kappa_full_label": cohen_kappa(["|".join(x) for x in a], ["|".join(y) for y in b]),
            "rows_to_resolve": resolve}
