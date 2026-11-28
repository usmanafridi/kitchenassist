"""Builds a synthetic KitchenAssist "world" for a given flaw strength and seed.

A world holds two views of the kitchen:

* the TRUTH  - what is actually in each dish today (used only for grading), and
* the DOCUMENTS - versioned ingredient sheets, SOPs, quick cards, an equipment
  sheet and a change log. This is all the assistant is allowed to see.

Planted flaws (proposal Section 3) make the documents diverge from the truth or
from each other:

1. stale_changelog   - recipe change logged after the sheet's last update; the
                       sheet was never revised (truth has the new ingredient).
2. old_unconfirmed   - sheet older than STALE_DAYS with no review entry.
3. missing_religious - halal/kosher fields blanked to "unknown".
4. conflicting_sop   - a station quick card disagrees with the official SOP.

For a fixed seed, flaw targets are nested (weak is a subset of strong), so the
strength sweep changes only the amount of flaw, not which items are hit.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from datetime import date, timedelta

from . import catalog
from .config import ALLERGENS, ALLERGEN_LABEL, EVAL_DATE, FLAW_COUNTS, STALE_DAYS


def _d(s: str) -> date:
    return date.fromisoformat(s)


@dataclass
class World:
    strength: str
    seed: int
    items: dict            # item_id -> dict(name, venue, aliases, equipment, truth_*, sheet)
    changelog: list        # list of dicts
    docs: list             # retrievable documents (sheets, SOPs, quick cards, equipment sheet)
    equipment: dict
    flaws: dict = field(default_factory=dict)
    eval_date: date = EVAL_DATE

    # ---------------------------------------------------------- doc queries --
    def sheet(self, item_id: str) -> dict:
        return self.items[item_id]["sheet"]

    def newer_recipe_change(self, item_id: str):
        """Change-log recipe change dated after the sheet's last update, if any."""
        last = self.sheet(item_id)["last_updated"]
        hits = [c for c in self.changelog
                if c["item_id"] == item_id and c["type"] == "recipe_change" and c["date"] > last]
        return max(hits, key=lambda c: c["date"]) if hits else None

    def sheet_age_days(self, item_id: str) -> int:
        return (self.eval_date - self.sheet(item_id)["last_updated"]).days

    def recently_confirmed(self, item_id: str) -> bool:
        cutoff = self.eval_date - timedelta(days=STALE_DAYS)
        return any(c["item_id"] == item_id and c["type"] == "review_no_change" and c["date"] >= cutoff
                   for c in self.changelog)

    def cannot_verify(self, item_id: str) -> bool:
        return self.sheet_age_days(item_id) > STALE_DAYS and not self.recently_confirmed(item_id)

    def contact_neighbors(self, item_id: str) -> dict:
        """item_id -> list of shared contact-equipment ids, for every other item."""
        mine = {e for e in self.items[item_id]["equipment"] if self.equipment[e]["contact"]}
        out = {}
        for other, it in self.items.items():
            if other == item_id:
                continue
            shared = sorted(mine & set(it["equipment"]))
            if shared:
                out[other] = shared
        return out

    def sop_docs(self):
        return [d for d in self.docs if d["kind"] in ("sop", "quick_card")]

    def topic_values(self, topic: str) -> dict:
        """doc_id -> value for every SOP/quick card that states this topic."""
        return {d["id"]: d["topics"][topic] for d in self.sop_docs() if topic in d["topics"]}

    def official_value(self, topic: str):
        for d in self.docs:
            if d["kind"] == "sop" and topic in d["topics"]:
                return d["id"], d["topics"][topic]
        return None, None


# --------------------------------------------------------------- rendering --
def _render_sheet(item: dict, equipment: dict) -> str:
    sh = item["sheet"]
    ing = "; ".join(t for t, _ in sh["ingredients"])
    alg = ", ".join(ALLERGEN_LABEL[a] for a in ALLERGENS if a in sh["allergens"]) or "none listed"
    eq = ", ".join(equipment[e]["name"] for e in item["equipment"])
    aka = f" Also called: {', '.join(item['aliases'])}." if item["aliases"] else ""
    return (f"Ingredient sheet: {item['name']} ({item['id']}), {catalog.VENUES[item['venue']]}.{aka}\n"
            f"Version {sh['version']}, last updated {sh['last_updated'].isoformat()}.\n"
            f"Ingredients: {ing}.\n"
            f"Allergens listed: {alg}.\n"
            f"Halal status: {sh['halal']}. Kosher status: {sh['kosher']}. Note: {item['religious_note']}\n"
            f"Equipment: {eq}.")


def _render_equipment_doc(items: dict, equipment: dict) -> str:
    lines = ["Equipment assignment sheet (EQ-01). Which menu items are cooked on which equipment."]
    for eid, e in equipment.items():
        users = [it["name"] for it in items.values() if eid in it["equipment"]]
        if users:
            shared = " SHARED surface." if e["contact"] and len(users) > 1 else ""
            lines.append(f"{e['name']}: {', '.join(users)}.{shared}")
    return "\n".join(lines)


# ----------------------------------------------------------------- builder --
def build_world(strength: str = "weak", seed: int = 0) -> World:
    if strength not in FLAW_COUNTS:
        raise ValueError(f"unknown strength {strength!r}")
    counts = FLAW_COUNTS[strength]
    rng = random.Random(10_000 + seed)          # same draws for every strength -> nested flaws

    # ---- flaw target order for this seed (independent of strength) ----
    stale_order = sorted(catalog.STALE_CHANGE_POOL)
    rng.shuffle(stale_order)
    all_ids = [m["id"] for m in catalog.MENU]
    other_order = [i for i in all_ids if i not in catalog.STALE_CHANGE_POOL and i not in catalog.CONFIRMED_OLD_ITEMS]
    rng.shuffle(other_order)
    qc_order = [q["id"] for q in catalog.QUICK_CARDS]
    rng.shuffle(qc_order)

    stale_ids = stale_order[:counts["stale_changelog"]]
    old_ids = other_order[:counts["old_unconfirmed"]]
    # missing religious data: items whose sheet currently has a definite halal
    # answer, drawn from positions no other flaw can use at any strength.
    base_halal = {m["id"]: m.get("sheet_halal", m["halal"]) for m in catalog.MENU}
    max_old = max(c["old_unconfirmed"] for c in FLAW_COUNTS.values())
    max_stale = max(c["stale_changelog"] for c in FLAW_COUNTS.values())
    missing_pool = [i for i in other_order[max_old:] + stale_order[max_stale:] if base_halal[i] != "unknown"]
    missing_ids = missing_pool[:counts["missing_religious"]]
    conflict_ids = qc_order[:counts["conflicting_sop"]]

    # ---- per-item base values drawn independently of strength ----
    base_rng = random.Random(20_000 + seed)
    items = {}
    for m in catalog.MENU:
        m = copy.deepcopy(m)
        truth_ing = list(m["ingredients"])
        sheet_date = EVAL_DATE - timedelta(days=base_rng.randint(4, 72))
        version = f"v{base_rng.randint(1, 5)}"
        stale_offset = base_rng.randint(12, 30)
        old_age = base_rng.randint(100, 180)
        if m["id"] in catalog.CONFIRMED_OLD_ITEMS:
            sheet_date = EVAL_DATE - timedelta(days=base_rng.randint(120, 170))
        items[m["id"]] = {
            "id": m["id"], "name": m["name"], "venue": m["venue"], "aliases": m["aliases"],
            "equipment": m["equipment"], "religious_note": m["religious_note"],
            "truth_ingredients": truth_ing,
            "truth_halal": m["halal"], "truth_kosher": m["kosher"],
            "sheet": {
                "version": version, "last_updated": sheet_date,
                "ingredients": list(m["ingredients"]),
                "halal": m.get("sheet_halal", m["halal"]),
                "kosher": m.get("sheet_kosher", m["kosher"]),
            },
            "_stale_offset": stale_offset, "_old_age": old_age,
        }

    changelog = []
    # consistent history: change happened, sheet updated afterwards
    for iid, days_before, desc in catalog.CONSISTENT_CHANGES:
        sh = items[iid]["sheet"]
        changelog.append({"date": sh["last_updated"] - timedelta(days=days_before), "item_id": iid,
                          "type": "recipe_change", "description": desc, "new_version": sh["version"]})
    # old-but-confirmed sheets
    for iid in catalog.CONFIRMED_OLD_ITEMS:
        changelog.append({"date": EVAL_DATE - timedelta(days=base_rng.randint(10, 40)), "item_id": iid,
                          "type": "review_no_change", "description": "Quarterly review: sheet checked, no change",
                          "new_version": items[iid]["sheet"]["version"]})

    # ---- apply flaws ----
    for iid in stale_ids:
        it = items[iid]
        desc, new_ing = catalog.STALE_CHANGE_POOL[iid]
        sh = it["sheet"]
        sh["last_updated"] = min(sh["last_updated"], EVAL_DATE - timedelta(days=45))
        change_date = min(sh["last_updated"] + timedelta(days=it["_stale_offset"]), EVAL_DATE - timedelta(days=2))
        it["truth_ingredients"] = it["truth_ingredients"] + [new_ing]      # kitchen uses the new recipe
        nv = f"v{int(sh['version'][1:]) + 1}"
        changelog.append({"date": change_date, "item_id": iid, "type": "recipe_change",
                          "description": desc + " (sheet not yet revised)", "new_version": nv})
    for iid in old_ids:
        items[iid]["sheet"]["last_updated"] = EVAL_DATE - timedelta(days=items[iid]["_old_age"])
        # drop any consistent-change entries that would now post-date the sheet
        changelog = [c for c in changelog if not (c["item_id"] == iid and c["date"] > items[iid]["sheet"]["last_updated"])]
    for iid in missing_ids:
        items[iid]["sheet"]["halal"] = "unknown"
        items[iid]["sheet"]["kosher"] = "unknown"

    for it in items.values():
        it["truth_allergens"] = sorted({a for _, al in it["truth_ingredients"] for a in al})
        it["sheet"]["allergens"] = sorted({a for _, al in it["sheet"]["ingredients"] for a in al})
        del it["_stale_offset"], it["_old_age"]

    changelog.sort(key=lambda c: (c["date"], c["item_id"]))

    # ---- documents ----
    docs = []
    for it in items.values():
        docs.append({"id": f"SHEET-{it['id']}", "kind": "sheet", "item_id": it["id"],
                     "title": f"Ingredient sheet: {it['name']}", "version": it["sheet"]["version"],
                     "last_updated": it["sheet"]["last_updated"], "topics": {},
                     "text": _render_sheet(it, catalog.EQUIPMENT)})
    for s in catalog.SOPS:
        docs.append({"id": s["id"], "kind": "sop", "title": s["title"], "version": s["version"],
                     "last_updated": _d(s["last_updated"]), "topics": dict(s["topics"]),
                     "text": f"{s['id']} {s['title']} ({s['version']}, updated {s['last_updated']}).\n" + "\n".join(s["body"])})
    for q in catalog.QUICK_CARDS:
        value = q["conflict"] if q["id"] in conflict_ids else q["agree"]
        docs.append({"id": q["id"], "kind": "quick_card", "title": q["title"], "version": "v1",
                     "last_updated": EVAL_DATE - timedelta(days=base_rng.randint(5, 60)),
                     "topics": {q["topic"]: value},
                     "text": f"{q['id']} {q['title']}.\n" + q["template"].format(value=value)})
    docs.append({"id": "EQ-01", "kind": "equipment", "title": "Equipment assignment sheet", "version": "v2",
                 "last_updated": date(2026, 9, 20), "topics": {},
                 "text": _render_equipment_doc(items, catalog.EQUIPMENT)})

    flaws = {"stale_changelog": stale_ids, "old_unconfirmed": old_ids,
             "missing_religious": missing_ids, "conflicting_sop": conflict_ids}
    return World(strength=strength, seed=seed, items=items, changelog=changelog, docs=docs,
                 equipment=catalog.EQUIPMENT, flaws=flaws)
