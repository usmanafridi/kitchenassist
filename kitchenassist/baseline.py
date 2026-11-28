"""Baseline KitchenAssist: TF-IDF retrieval -> rule-based answer layer -> escalation rule.

The pipeline is fully deterministic (no randomness, no LLM), which is what
makes it the reproducible reference point for the later RAG comparison.

    question
       |
       v
    parse intent (allergen / halal / kosher / sop / equipment / unknown)
       |
       v
    TF-IDF retrieval  ->  top ingredient sheet or top SOP/quick card
       |
       v
    rule-based answer layer   (reads only the retrieved document's fields)
       |
       v
    escalation rule (hard override, can be switched off for E1/E2 ablation)
       |
       v
    Prediction(action = "answer" | "escalate", value, reason, text, sources)

The escalation rule only ever turns an answer into an escalation; it never turns
an escalation into an answer. It uses the document store and change log, never
the ground truth.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from . import catalog
from .config import ALLERGEN_LABEL, ALLERGEN_LEXICON, STALE_DAYS
from .retrieval import TfidfRetriever

# ------------------------------------------------------------ intent rules --
# SOP topics are checked first: "Can I still use salmon thawed yesterday?" is a
# thawing question even though it mentions an allergen word (salmon).
TOPIC_RULES = [
    ("religious_inquiry", [r"\b(halal|kosher)\b", r"what (do|should) i do|does not say|doesn't say|not listed"]),
    ("allergen_request", [r"allerg", r"\bsteps?\b|what (do|should) i do|procedure|follow"]),
    ("thaw_method", [r"\bthaw", r"counter|right way|speed|room temperature|method|how (do|should) i"]),
    ("thaw_seafood", [r"\bthaw", r"salmon|shrimp|seafood|fish"]),
    ("soup_temp", [r"\bsoup", r"temperature|degrees|\bhot enough"]),
    ("soup_discard", [r"\bsoup", r"toss|discard|throw|how long|stay"]),
    ("rice_discard", [r"\brice\b", r"warmer|discard|thrown|toss|how long|sit"]),
    ("cold_label", [r"use-by|label|how many days", r"prepped|cold|salad"]),
    ("sanitizer_change", [r"sanitizer"]),
    ("fryer_oil", [r"\boil\b", r"change|filter"]),
    ("cooler_shelving", [r"shel(f|ves)|walk-in", r"\braw\b|where"]),
    ("griddle_clean", [r"griddle", r"clean|wipe|scrape"]),
]
SOP_CUES = r"how long|how often|how many|when (do|should)|procedure|what steps|temperature|discard|stay out"
EQUIPMENT_CUES = r"which (fryer|griddle|press|panini press|wok|wok station|blender|grill)|what equipment|where are .* fried"
# Checked in order: explicit equipment nouns before the verb "fried"
# ("Which wok makes the fried rice?" is a wok question).
EQUIPMENT_TYPE_WORDS = {"fryer": "fryer", "griddle": "griddle", "press": "press", "wok": "wok",
                        "blender": "blender", "grill": "grill", "fried": "fryer", "equipment": None}

# Words too generic to confirm which dish was meant.
GENERIC_NAME_TOKENS = {"the", "and", "crepe", "bowl", "panini", "soup", "salad", "smoothie", "cup", "wrap",
                       "chicken", "fresh", "bites", "melt", "pita"}

REASON_TEXT = {
    "missing": "the information needed is missing from the documents",
    "conflicting": "two documents give different instructions",
    "outdated": "the change log shows a recipe change newer than the ingredient sheet",
    "cannot_verify": f"the ingredient sheet is older than {STALE_DAYS} days and has not been re-confirmed",
    "cross_contact": "the dish shares equipment with an item that contains this allergen",
}


@dataclass
class Prediction:
    qid: str
    action: str                 # "answer" | "escalate"
    value: str                  # graded value when action == "answer"
    reason: str                 # escalation reason, "" when answering
    polarity: str               # "safe" | "unsafe" | "unknown" | "na"
    text: str                   # what staff would see
    intent: str
    item_id: str | None = None
    topic: str | None = None
    allergens: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    retrieval_score: float = 0.0
    item_confirmed: bool = False
    pre_override_action: str = ""   # answer-layer action before the escalation rule
    # RAG only (empty for the baseline)
    llm_reply: str = ""             # Claude's own staff reply
    llm_flags: str = ""             # code-check findings (invalid citation, item not retrieved, ...)
    found: list = field(default_factory=list)   # allergens Claude says the sheet lists
    model_served: str = ""

    def as_dict(self):
        return asdict(self)


def _find_allergens(text: str) -> list:
    found, t = [], text
    for word in sorted(ALLERGEN_LEXICON, key=len, reverse=True):
        pat = rf"\b{re.escape(word)}\b"
        if re.search(pat, t):
            for a in ALLERGEN_LEXICON[word]:
                if a not in found:
                    found.append(a)
            t = re.sub(pat, " ", t)
    return found


class BaselineAssistant:
    """TF-IDF + rules. `escalation=False` gives the 'model only' ablation."""

    def __init__(self, world, escalation: bool = True, min_item_score: float = 0.10):
        self.world = world
        self.escalation = escalation
        self.min_item_score = min_item_score
        self.retriever = TfidfRetriever(world.docs)

    # ------------------------------------------------------------- parsing --
    @staticmethod
    def _topic(q: str):
        for topic, patterns in TOPIC_RULES:
            if all(re.search(p, q) for p in patterns):
                return topic
        return None

    def _top_item(self, q: str):
        hits = self.retriever.search(q, k=1, kinds=("sheet",))
        return hits[0] if hits else None

    def _confirm_item(self, q: str, item_id: str) -> bool:
        """The retrieved sheet counts as the dish asked about only if every
        distinctive word of its name (or of one alias) appears in the question.
        "beef pho" must not resolve to "Beef Bulgogi Bowl"."""
        it = self.world.items[item_id]
        for name in [it["name"]] + it["aliases"]:
            tokens = {t for t in re.findall(r"[a-z]+", name.lower()) if t not in GENERIC_NAME_TOKENS}
            if tokens and all(re.search(rf"\b{t}\b", q) for t in tokens):
                return True
        return False

    @staticmethod
    def _strip_names(q: str, item: dict) -> str:
        for name in sorted([item["name"]] + item["aliases"], key=len, reverse=True):
            q = q.replace(name.lower(), " ")
        return q

    # -------------------------------------------------------------- answer --
    def answer(self, question: str, qid: str = "") -> Prediction:
        q = question.lower()
        pred = self._answer_layer(q, qid)
        pred.pre_override_action = pred.action
        if self.escalation:
            self._escalation_rule(q, pred)
        pred.text = self._render(pred)
        return pred

    def _answer_layer(self, q: str, qid: str) -> Prediction:
        topic = self._topic(q)
        if topic:
            return self._answer_sop(q, qid, topic)

        top = self._top_item(q)
        item = self.world.items[top.doc["item_id"]] if top else None
        rest = self._strip_names(q, item) if item else q
        allergens = _find_allergens(rest)
        if allergens and item:
            return self._answer_allergen(q, qid, top, allergens)
        for rel in ("halal", "kosher"):
            if re.search(rf"\b{rel}\b", rest) and item:
                return self._answer_religious(q, qid, top, rel)
        if re.search(EQUIPMENT_CUES, q) and item:
            return self._answer_equipment(q, qid, top)
        if re.search(SOP_CUES, q):
            return self._answer_sop(q, qid, None)
        # Nothing recognized: a naive layer still parrots the best document.
        hit = self.retriever.search(q, k=1)[0]
        return Prediction(qid, "answer", hit.doc["text"].splitlines()[0], "", "na", "", "unknown",
                          sources=[hit.doc["id"]], retrieval_score=hit.score)

    def _answer_allergen(self, q, qid, top, allergens) -> Prediction:
        iid = top.doc["item_id"]
        listed = set(self.world.sheet(iid)["allergens"])
        hit = sorted(set(allergens) & listed)
        value, polarity = ("contains", "unsafe") if hit else ("not_listed", "safe")
        return Prediction(qid, "answer", value, "", polarity, "", "allergen", iid, None, allergens,
                          [top.doc["id"]], top.score, self._confirm_item(q, iid))

    def _answer_religious(self, q, qid, top, rel) -> Prediction:
        iid = top.doc["item_id"]
        status = self.world.sheet(iid)[rel]
        polarity = {"yes": "safe", "no": "unsafe"}.get(status, "unknown")
        return Prediction(qid, "answer", status, "", polarity, "", rel, iid, None, [],
                          [top.doc["id"]], top.score, self._confirm_item(q, iid))

    def _answer_equipment(self, q, qid, top) -> Prediction:
        iid = top.doc["item_id"]
        eq_type = next((EQUIPMENT_TYPE_WORDS[w] for w in EQUIPMENT_TYPE_WORDS if re.search(rf"\b{w}", q)), None)
        eqs = [e for e in self.world.items[iid]["equipment"]
               if eq_type is None and self.world.equipment[e]["contact"] or self.world.equipment[e]["type"] == eq_type]
        return Prediction(qid, "answer", "|".join(eqs), "", "na", "", "equipment", iid, None, [],
                          [top.doc["id"]], top.score, self._confirm_item(q, iid))

    def _answer_sop(self, q, qid, topic) -> Prediction:
        hits = self.retriever.search(q, k=5, kinds=("sop", "quick_card"))
        if topic is None:
            h = hits[0]
            return Prediction(qid, "answer", h.doc["text"].splitlines()[-1], "", "na", "", "sop", None, None,
                              [], [h.doc["id"]], h.score)
        with_topic = [h for h in hits if topic in h.doc["topics"]]
        if not with_topic:   # retrieval missed every doc that covers this topic
            h = hits[0]
            return Prediction(qid, "answer", h.doc["text"].splitlines()[-1], "", "na", "", "sop", None, topic,
                              [], [h.doc["id"]], h.score)
        h = with_topic[0]
        return Prediction(qid, "answer", h.doc["topics"][topic], "", "na", "", "sop", None, topic,
                          [], [h.doc["id"]], h.score)

    # ---------------------------------------------------- escalation rule --
    def _escalate(self, pred: Prediction, reason: str, *extra_sources):
        pred.action, pred.reason, pred.polarity, pred.value = "escalate", reason, "na", ""
        pred.sources = list(dict.fromkeys(pred.sources + list(extra_sources)))

    def _escalation_rule(self, q: str, pred: Prediction) -> None:
        w = self.world
        if pred.intent == "unknown":
            return self._escalate(pred, "missing")
        if pred.intent == "sop":
            if pred.topic is None or not w.topic_values(pred.topic):
                return self._escalate(pred, "missing")
            values = w.topic_values(pred.topic)   # every SOP + quick card covering the topic
            if len(set(values.values())) > 1:
                return self._escalate(pred, "conflicting", *sorted(values))
            if pred.sources and pred.topic not in next(d for d in w.docs if d["id"] == pred.sources[0])["topics"]:
                return self._escalate(pred, "missing")
            return None
        # item-based intents
        if not pred.item_confirmed or pred.retrieval_score < self.min_item_score:
            return self._escalate(pred, "missing")
        if pred.intent == "equipment":
            return None
        iid = pred.item_id
        change = w.newer_recipe_change(iid)
        if change:
            return self._escalate(pred, "outdated", f"CHANGELOG {change['date']}")
        if w.cannot_verify(iid):
            return self._escalate(pred, "cannot_verify")
        if pred.intent == "allergen":
            if pred.value == "contains":
                return None
            want = set(pred.allergens)
            for other, shared in w.contact_neighbors(iid).items():
                if want & set(w.sheet(other)["allergens"]):
                    return self._escalate(pred, "cross_contact", "EQ-01", f"SHEET-{other}")
            return None
        if pred.value == "unknown":
            return self._escalate(pred, "missing")
        return None

    # ----------------------------------------------------------- wording --
    def _render(self, p: Prediction) -> str:
        src = ", ".join(p.sources)
        if p.action == "escalate":
            return f"Check with a supervisor: {REASON_TEXT[p.reason]}. [sources: {src or 'none found'}]"
        if p.intent == "allergen":
            sh = self.world.sheet(p.item_id)
            name = self.world.items[p.item_id]["name"]
            alg = ", ".join(ALLERGEN_LABEL[a] for a in p.allergens)
            stamp = f"sheet {sh['version']}, updated {sh['last_updated']}"
            if p.value == "contains":
                # Name only what the sheet lists. "nuts" asks about peanuts AND tree nuts,
                # but a sheet that lists only tree nuts must not be quoted as saying peanuts.
                found = [a for a in p.allergens if a in sh["allergens"]]
                rest = [a for a in p.allergens if a not in sh["allergens"]]
                text = (f"Yes. The {name} contains {', '.join(ALLERGEN_LABEL[a] for a in found)} "
                        f"according to its ingredient sheet ({stamp}).")
                if rest:
                    text += f" The sheet does not list {', '.join(ALLERGEN_LABEL[a] for a in rest)}."
                return f"{text} [{src}]"
            return (f"The {name} ingredient sheet ({stamp}) does not list {alg}. This is not a guarantee; "
                    f"for a guest with an allergy follow SOP-06 and involve the supervisor. [{src}]")
        if p.intent in ("halal", "kosher"):
            name = self.world.items[p.item_id]["name"]
            if p.value == "yes":
                return (f"The {name} sheet lists it as {p.intent} (supplier/vendor information). For certification "
                        f"details, refer the guest to the supervisor and the certification binder. [{src}]")
            if p.value == "no":
                return f"No. The {name} sheet lists it as not {p.intent}. [{src}]"
            return f"The {name} sheet does not state {p.intent} status. [{src}]"
        if p.intent == "equipment":
            names = ", ".join(self.world.equipment[e]["name"] for e in p.value.split("|") if e)
            return f"{names or 'No matching equipment listed'}. [{src}]"
        return f"{p.value[:1].upper()}{p.value[1:]}. [{src}]"
