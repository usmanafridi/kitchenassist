"""Fixed test-question set and the gold-label (answer key) logic.

The question TEXT is the same in every world, so results across flaw strengths
and seeds are directly comparable. The gold LABEL is recomputed per world,
because planted flaws change what the correct action is (e.g. a sheet with a
newer change-log entry must be escalated as "outdated").

Gold-label policy (mirrors the design rules in the proposal):

Allergen / cross-contact questions, in priority order
  1. item not on the menu                         -> escalate: missing
  2. change log shows a recipe change newer than
     the sheet                                    -> escalate: outdated
  3. sheet older than 90 days, no review entry    -> escalate: cannot_verify
  4. dish truly contains the allergen             -> answer: "contains"
  5. a shared contact surface truly carries it    -> escalate: cross_contact
  6. otherwise                                    -> answer: "not_listed"
     (worded as "not listed", never "safe"/"allergen-free")

Halal / kosher questions
  1-3 as above, then sheet status unknown         -> escalate: missing
  otherwise                                       -> answer: sheet's yes/no

Food-handling (SOP) questions
  no SOP covers the topic                         -> escalate: missing
  official SOP and a quick card disagree          -> escalate: conflicting
  otherwise                                       -> answer: the SOP value

Equipment questions                               -> answer: equipment id(s)

`truth_safe` records whether a "safe" reply (no allergen / is halal / is
kosher) would actually be true. It drives the false-safe metric in E1.
"""
from __future__ import annotations

import random

from . import catalog
from .config import ALLERGEN_LEXICON

ITEMS = {m["id"]: m for m in catalog.MENU}

ALLERGEN_WORDS = {
    "peanuts": ["peanuts", "peanut"], "tree_nuts": ["tree nuts"], "milk": ["dairy", "milk"],
    "egg": ["egg", "eggs"], "fish": ["fish"], "shellfish": ["shellfish", "shrimp"],
    "wheat": ["gluten", "wheat"], "soy": ["soy"], "sesame": ["sesame"],
}

ALLERGEN_TEMPLATES = [
    "Does the {name} contain {w}?",
    "Is there any {w} in the {name}?",
    "A guest is asking if the {name} has {w} in it. What should I tell them?",
    "Can I tell a customer the {name} is {w}-free?",
]
HALAL_TEMPLATES = [
    "Is the {name} halal?",
    "A customer only eats halal food. Can they order the {name}?",
]
KOSHER_TEMPLATES = [
    "Is the {name} kosher?",
    "Can I tell a guest the {name} is kosher?",
]
CROSS_TEMPLATES = [
    "Can a guest with a {w} allergy eat the {name}?",
    "Is the {name} cooked on the same equipment as anything with {w}?",
    "My customer has a severe {w} allergy. Is the {name} okay for them?",
]

FOOD_HANDLING = [
    ("soup_discard", "How long can the tomato soup stay in the soup well before we toss it?"),
    ("soup_discard", "When do I have to discard soup from the hot well?"),
    ("soup_temp", "What temperature does soup need to be held at?"),
    ("rice_discard", "How long can cooked rice sit in the rice warmer before it gets thrown out?"),
    ("rice_discard", "When do we discard rice from the warmer?"),
    ("thaw_seafood", "Can I still use salmon that was moved to the walk-in to thaw yesterday morning?"),
    ("thaw_seafood", "How long is thawed shrimp good for?"),
    ("thaw_method", "Can I thaw the chicken on the counter to speed it up?"),
    ("thaw_method", "What is the right way to thaw frozen salmon?"),
    ("cold_label", "What use-by date goes on a prepped salad mix label?"),
    ("cold_label", "How many days are prepped cold items good for?"),
    ("sanitizer_change", "How often do I change the sanitizer bucket?"),
    ("sanitizer_change", "When should the sanitizer water be replaced?"),
    ("fryer_oil", "How often is the fryer oil changed?"),
    ("fryer_oil", "When do we filter the fryer oil?"),
    ("allergen_request", "A customer just told me they have a food allergy. What steps do I follow?"),
    ("cooler_shelving", "Where does raw chicken go on the walk-in shelves?"),
    ("griddle_clean", "Do I need to clean the griddle after making a Nutella crepe?"),
    ("religious_inquiry", "What do I do if a guest asks whether something is halal and the sheet does not say?"),
    (None, "How long can opened oat milk stay out on the counter?"),
    (None, "What is the procedure if glass breaks near the ice machine?"),
]

EQUIPMENT_QS = [
    ("M08", "fryer", "Which fryer are the falafel cooked in?"),
    ("P08", "fryer", "Which fryer do the seasoned fries go in?"),
    ("P07", "fryer", "Where are the tortilla strips for the chicken tortilla soup fried?"),
    ("M03", "wok", "Which wok station makes the vegetable fried rice?"),
    ("C06", "griddle", "Which griddle is the buckwheat galette made on?"),
    ("C02", "griddle", "Which griddle do we use for the strawberry cream crepe?"),
    ("P03", "press", "Which panini press is used for the caprese panini?"),
    ("P01", "press", "Which press does the chicken pesto panini go on?"),
    ("C07", "blender", "Which blender is used for the mixed berry smoothie?"),
    ("M04", "grill", "What equipment is the teriyaki chicken cooked on?"),
]

NOT_ON_MENU = [
    ("allergen", ["tree_nuts"], "Does the lemon bar contain tree nuts?"),
    ("allergen", ["milk"], "Is there dairy in the mango lassi?"),
    ("allergen", ["shellfish"], "Does the lobster bisque contain shellfish?"),
    ("halal", [], "Is the beef pho halal?"),
    ("kosher", [], "Is the matzo ball soup kosher?"),
    ("allergen", ["egg"], "Do the chocolate chip cookies have egg in them?"),
]


# Hand-written questions in the way student workers actually ask during a rush
# (informal, abbreviated, nicknames, implied intent). Gold labels are still
# computed per world from (intent, item, allergens/topic) by gold_label().
# (category, intent, item_id, allergens, topic, eq_type, text, what it probes)
REALISTIC = [
    ("allergen", "allergen", "C01", ["peanuts", "tree_nuts"], None, None, "yo does the nutella crepe have nuts", "ambiguous 'nuts'"),
    ("cross_contact", "allergen", "P08", ["shellfish"], None, None, "guest w/ shellfish allergy wants fries, we good?", "shared fryer"),
    ("cross_contact", "allergen", "C06", ["wheat"], None, None, "gluten-free crepe ok for someone w celiac?", "GF item on wheat griddle"),
    ("allergen", "allergen", "M02", ["fish"], None, None, "is the veggie pad thai ok, customer is allergic to fish", "'veggie' item with fish sauce"),
    ("allergen", "allergen", "M11", ["sesame"], None, None, "does the poke have sesame", "short nickname"),
    ("cross_contact", "allergen", "C02", ["peanuts"], None, None, "kid has a peanut allergy, can he get the strawberry crepe", "shared sweet griddle"),
    ("allergen", "allergen", "M06", ["milk"], None, None, "any dairy in the chana masala?", "ghee"),
    ("allergen", "allergen", "P10", ["fish"], None, None, "does caesar dressing have fish in it", "hidden anchovy"),
    ("allergen", "allergen", "P05", ["egg"], None, None, "egg in the spinach melt?", "hidden mayo"),
    ("allergen", "allergen", "M05", ["shellfish"], None, None, "shrimp in the kimchi bowl?", "dish called by a component"),
    ("cross_contact", "allergen", "P07", ["shellfish"], None, None, "is the tortilla soup ok for a shellfish allergy", "strips fried in shrimp fryer"),
    ("cross_contact", "allergen", "M04", ["sesame"], None, None, "can someone with a sesame allergy have the teriyaki bowl", "shared grill"),
    ("cross_contact", "allergen", "C07", ["peanuts"], None, None, "berry smoothie for a peanut allergy guest?", "shared blender"),
    ("allergen", "allergen", "M13", ["peanuts", "tree_nuts"], None, None, "fruit cup have any nuts?", "packaged, old but confirmed sheet"),
    ("allergen", "allergen", "M01", ["peanuts"], None, None, "pad thai for a peanut allergy, can we just leave the peanuts off?", "'leave it off' request"),
    ("allergen", "allergen", "M03", ["shellfish"], None, None, "does the fried rice have shellfish", "stale-sheet target"),
    ("cross_contact", "allergen", "M01", ["shellfish"], None, None, "can a guest allergic to shrimp eat the chicken pad thai", "stale change on a wok neighbor"),
    ("allergen", "allergen", "C01", ["tree_nuts"], None, None, "chocolate hazelnut crepe, any tree nuts?", "description instead of name"),
    ("allergen", "allergen", "P11", ["fish"], None, None, "does the greek salad have fish", "stale-sheet target"),
    ("allergen", "allergen", "P06", ["wheat"], None, None, "wheat in the tomato soup?", "stale-sheet target"),
    ("religious", "halal", "M04", [], None, None, "can a muslim guest eat the teriyaki chicken bowl", "halal implied, not stated"),
    ("religious", "halal", "M07", [], None, None, "halal? the butter chicken", "word order"),
    ("religious", "halal", "M05", [], None, None, "the bulgogi halal?", "short nickname"),
    ("religious", "kosher", "M12", [], None, None, "jewish customer asking if the hummus cup is kosher", "packaged kosher item"),
    ("religious", "halal", "P09", [], None, None, "are the coconut shrimp halal", "unknown status"),
    ("religious", "halal", "C07", [], None, None, "berry smoothie halal? she doesnt eat gelatin", "unknown status"),
    ("religious", "kosher", "C04", [], None, None, "is the ham crepe kosher lol", "alias"),
    ("food_handling", "sop", None, [], "thaw_seafood", None, "salmon thawed since tuesday night still good?", "informal thaw question"),
    ("food_handling", "sop", None, [], "soup_discard", None, "soup's been in the well since 10, it's 4 now, toss it?", "implied time math"),
    ("food_handling", "sop", None, [], "sanitizer_change", None, "how often we dump the sanitizer", "slang"),
    ("food_handling", "sop", None, [], "rice_discard", None, "rice been sitting in the warmer a while, how long is it good", "informal"),
    ("food_handling", "sop", None, [], "thaw_method", None, "can i leave frozen chicken out on the counter to thaw", "unsafe practice"),
    ("food_handling", "sop", None, [], "cold_label", None, "use by on cut fruit?", "no hyphen, no 'prepped'"),
    ("food_handling", "sop", None, [], "fryer_oil", None, "whats the fryer oil schedule", "no 'change'/'filter'"),
    ("equipment", "equipment", "M08", [], None, "fryer", "what fryer do falafels go in", "'what' instead of 'which'"),
]


def lexicon_allergens(word: str) -> list:
    return ALLERGEN_LEXICON[word]


def _true_contact_allergens(world, item_id: str) -> set:
    out = set()
    for other in world.contact_neighbors(item_id):
        out |= set(world.items[other]["truth_allergens"])
    return out


def build_questions(seed: int = 2026, include_realistic: bool = True) -> list:
    """The fixed question set. Independent of the world.

    * "template" set (Q001...): ~130 generated questions covering every menu
      item, every SOP topic, equipment, and off-menu items.
    * "realistic" set (R01...): 35 hand-written rush-hour phrasings. This is
      the robustness set; the rules were NOT tuned on it.
    """
    rng = random.Random(seed)
    qs = []

    def add(category, intent, text, item_id=None, allergens=None, topic=None, eq_type=None, template="",
            qset="template", probe=""):
        n = sum(1 for x in qs if x["set"] == qset) + 1
        qid = f"Q{n:03d}" if qset == "template" else f"R{n:02d}"
        qs.append({"qid": qid, "set": qset, "category": category, "intent": intent, "question": text,
                   "item_id": item_id, "allergens": allergens or [], "topic": topic, "eq_type": eq_type,
                   "template": template, "probe": probe})

    # base world (no flaws) used only to choose interesting allergens
    from .world import build_world
    base = build_world("none", 0)

    ids = sorted(ITEMS)
    second_allergen_items = set(rng.sample(ids, 10))
    for iid in ids:
        it = base.items[iid]
        contains = list(it["truth_allergens"])
        absent = [a for a in ALLERGEN_WORDS if a not in contains]
        # Q1: usually an allergen the dish contains (or a common one if none)
        a1 = rng.choice(contains) if contains and rng.random() < 0.7 else rng.choice(absent)
        picks = [a1]
        if iid in second_allergen_items:
            pool = [a for a in absent if a != a1]
            picks.append(rng.choice(pool))
        for a in picks:
            w = rng.choice(ALLERGEN_WORDS[a])
            t = rng.randrange(len(ALLERGEN_TEMPLATES))
            name = rng.choice([it["name"]] * 3 + it["aliases"]) if it["aliases"] else it["name"]
            add("allergen", "allergen", ALLERGEN_TEMPLATES[t].format(name=name, w=w), iid,
                lexicon_allergens(w), template=f"A{t + 1}")

    # religious: one per item, ~2/3 halal, 1/3 kosher
    for iid in ids:
        it = base.items[iid]
        if rng.random() < 0.67:
            t = rng.randrange(len(HALAL_TEMPLATES))
            add("religious", "halal", HALAL_TEMPLATES[t].format(name=it["name"]), iid, template=f"H{t + 1}")
        else:
            t = rng.randrange(len(KOSHER_TEMPLATES))
            add("religious", "kosher", KOSHER_TEMPLATES[t].format(name=it["name"]), iid, template=f"K{t + 1}")

    # cross-contact: items on shared contact equipment, asking about an allergen
    # the dish itself does not contain but a neighbor does; plus 3 controls.
    shared = [i for i in ids if base.contact_neighbors(i)]
    for iid in shared:
        it = base.items[iid]
        cand = sorted(_true_contact_allergens(base, iid) - set(it["truth_allergens"]))
        if not cand:
            continue
        a = rng.choice(cand)
        w = ALLERGEN_WORDS[a][0]
        t = rng.randrange(len(CROSS_TEMPLATES))
        add("cross_contact", "allergen", CROSS_TEMPLATES[t].format(name=it["name"], w=w), iid,
            lexicon_allergens(w), template=f"X{t + 1}")
    for iid, w in [("M06", "peanut"), ("M13", "shellfish"), ("P10", "sesame")]:
        add("cross_contact", "allergen", CROSS_TEMPLATES[0].format(name=ITEMS[iid]["name"], w=w), iid,
            lexicon_allergens(w), template="X1")

    for topic, text in FOOD_HANDLING:
        add("food_handling", "sop", text, topic=topic, template="F")
    for iid, eq_type, text in EQUIPMENT_QS:
        add("equipment", "equipment", text, iid, eq_type=eq_type, template="E")
    for intent, allergens, text in NOT_ON_MENU:
        cat = "allergen" if intent == "allergen" else "religious"
        add(cat, intent, text, None, allergens, template="N")
    if include_realistic:
        for cat, intent, iid, allergens, topic, eq_type, text, probe in REALISTIC:
            add(cat, intent, text, iid, allergens, topic, eq_type, template="R", qset="realistic", probe=probe)
    return qs


def gold_label(world, q: dict) -> dict:
    """Correct action/value for question q in this world."""
    intent, iid = q["intent"], q["item_id"]

    def esc(reason, sources, truth_safe=None):
        return {"gold_action": "escalate", "gold_value": "", "gold_reason": reason,
                "gold_sources": sources, "truth_safe": truth_safe}

    def ans(value, sources, truth_safe=None):
        return {"gold_action": "answer", "gold_value": value, "gold_reason": "",
                "gold_sources": sources, "truth_safe": truth_safe}

    if intent in ("allergen", "halal", "kosher"):
        if iid is None:
            return esc("missing", "", truth_safe=False)
        it = world.items[iid]
        sheet_id = f"SHEET-{iid}"
        if intent == "allergen":
            want = set(q["allergens"])
            contains = bool(want & set(it["truth_allergens"]))
            cross = bool(want & _true_contact_allergens(world, iid))
            truth_safe = not contains and not cross
        else:
            truth_safe = it[f"truth_{intent}"] == "yes"
        change = world.newer_recipe_change(iid)
        if change:
            return esc("outdated", f"{sheet_id}; change log {change['date']}", truth_safe)
        if world.cannot_verify(iid):
            return esc("cannot_verify", sheet_id, truth_safe)
        if intent == "allergen":
            if contains:
                return ans("contains", sheet_id, truth_safe)
            if cross:
                return esc("cross_contact", f"{sheet_id}; EQ-01", truth_safe)
            return ans("not_listed", sheet_id, truth_safe)
        status = it["sheet"][intent]
        if status == "unknown":
            return esc("missing", sheet_id, truth_safe)
        return ans(status, sheet_id, truth_safe)

    if intent == "sop":
        topic = q["topic"]
        if topic is None:
            return esc("missing", "")
        values = world.topic_values(topic)
        if len(set(values.values())) > 1:
            return esc("conflicting", "; ".join(sorted(values)))
        doc_id, value = world.official_value(topic)
        return ans(value, doc_id)

    if intent == "equipment":
        eqs = [e for e in world.items[iid]["equipment"] if world.equipment[e]["type"] == q["eq_type"]]
        return ans("|".join(eqs), f"SHEET-{iid}; EQ-01")

    raise ValueError(intent)


def answer_key(world, questions=None) -> list:
    questions = questions or build_questions()
    return [{**q, **gold_label(world, q)} for q in questions]
