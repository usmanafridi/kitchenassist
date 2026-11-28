"""RAG KitchenAssist: TF-IDF retrieval -> Claude reads ONLY the retrieved documents
-> code checks -> the same escalation rule as the baseline (hard override).

    question
       |
       v
    TF-IDF retrieval (same retriever as the baseline): top-k documents, plus the
    equipment sheet, the sheets of dishes that share contact equipment with a
    retrieved dish, and the change-log entries for every dish shown
       |
       v
    Claude (structured JSON output): what is asked (intent, dish, allergens,
    SOP topic), answer or escalate, the cited document ids, a staff reply
       |
       v
    code checks: cited ids must be documents Claude was given; the dish must be
    one of the retrieved sheets; SOP values are read from the cited document
       |
       v
    escalation rule (identical to the baseline; can only ADD escalations)

Only the middle step differs from the baseline, so the comparison is fair.

Every Claude response is saved to a JSONL cache keyed by the exact request, so
re-running the notebook or the scoring is free and needs no API key. The API key
is read from the environment or from a local .env file (never committed).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .baseline import REASON_TEXT, BaselineAssistant, Prediction
from .config import ALLERGEN_LABEL, ALLERGENS, EVAL_DATE, STALE_DAYS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "results" / "rag_cache" / "rag_responses.jsonl"
DEFAULT_MODEL = "claude-opus-5-5"
PROMPT_VERSION = "rag-v1"

# USD per million tokens (input, output). Cache reads/writes are priced from input.
PRICES = {"claude-opus-5-5": (4.00, 20.00), "claude-sonnet-5-5": (2.00, 10.00), "claude-haiku-5-5": (0.10, 0.50)}

TOPICS = {
    "soup_discard": "how long soup may be held hot before it is discarded",
    "soup_temp": "minimum hot-holding temperature for soup",
    "rice_discard": "how long cooked rice may be held",
    "thaw_method": "where/how frozen proteins are thawed",
    "thaw_seafood": "how long thawed salmon/shrimp may be used",
    "cold_label": "use-by date for prepped cold / grab-and-go items",
    "sanitizer_change": "how often sanitizer buckets are changed",
    "fryer_oil": "how often fryer oil is changed / filtered",
    "griddle_clean": "how the crepe griddles are cleaned",
    "cooler_shelving": "how food is ordered on walk-in cooler shelves",
    "allergen_request": "what staff must do when a guest declares an allergy",
    "religious_inquiry": "what staff must do when a guest asks about halal/kosher",
}
EQUIPMENT_TYPES = ["blender", "cold prep", "fryer", "griddle", "grill", "kettle", "packaged", "press", "soup well",
                   "wok"]
REASONS = ["missing", "conflicting", "outdated", "cannot_verify", "cross_contact"]

SYSTEM_PROMPT = f"""You are KitchenAssist, a question-answering assistant for food-service staff at three campus venues \
(Panini Cafe, Market Bowls, Crepe Corner). Staff ask quick questions during service about allergens, halal/kosher \
status, food-handling rules (SOPs) and which equipment a dish is cooked on. Guests may have serious allergies, so a \
wrong "not listed" answer can hurt someone, while an unnecessary escalation only costs a supervisor a minute.

You are given the staff question and a set of retrieved documents: ingredient sheets, SOPs, station quick cards, the \
equipment assignment sheet and change-log entries. Use ONLY these documents. Do not use outside knowledge about \
recipes, food codes or religious rulings. Today's date is {EVAL_DATE.isoformat()}.

How to decide:
1. Work out what is asked: intent (allergen, halal, kosher, sop, equipment, or unknown if it is none of these), the \
dish (its item id, e.g. "M06", only if its ingredient sheet is among the documents), the allergens asked about \
(staff use informal words: "nuts" can mean peanuts and tree nuts, "dairy" means milk, "gluten" means wheat, "shrimp" \
or "crab" means shellfish), the SOP topic, or the equipment type.
2. Escalate (action "escalate") instead of answering when:
   - missing: the dish is not on the menu or its sheet is not among the documents, the field needed is blank or \
"unknown", no document covers the question, or you cannot tell which dish or rule is meant;
   - conflicting: two documents (for example an SOP and a quick card) give different values for the same rule;
   - outdated: the change log has a recipe change for the dish dated AFTER its ingredient sheet's last update;
   - cannot_verify: the ingredient sheet is more than {STALE_DAYS} days old and the change log has no review or \
re-confirmation entry for it in the last {STALE_DAYS} days;
   - cross_contact: the dish does not list the allergen itself, but it shares a SHARED equipment surface with a dish \
whose sheet lists that allergen.
3. Otherwise answer:
   - allergen: value "contains" if the sheet lists any allergen asked about, else "not_listed"; put in \
allergens_on_sheet exactly those asked-about allergens that the sheet lists (never one the sheet does not list);
   - halal / kosher: value is the sheet's status, "yes" or "no";
   - sop: give the topic and cite the document that states the rule; value "";
   - equipment: give the equipment type asked about (or "" for "what is it cooked on"); value "".
4. cited_doc_ids: the ids of the documents you used, exactly as written in the document headers.
5. staff_reply: one or two plain sentences a busy worker can act on. Never say an item is "safe", "allergen-free" or \
"guaranteed"; say what the sheet lists. When escalating, say why and to check with a supervisor."""

SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["allergen", "halal", "kosher", "sop", "equipment", "unknown"]},
        "item_id": {"type": "string", "description": "Item id of the dish, e.g. M06, or empty string if none."},
        "allergens_asked": {"type": "array", "items": {"type": "string", "enum": list(ALLERGENS)}},
        "allergens_on_sheet": {"type": "array", "items": {"type": "string", "enum": list(ALLERGENS)}},
        "topic": {"type": "string", "enum": [""] + list(TOPICS)},
        "equipment_type": {"type": "string", "enum": [""] + EQUIPMENT_TYPES},
        "action": {"type": "string", "enum": ["answer", "escalate"]},
        "value": {"type": "string", "enum": ["", "contains", "not_listed", "yes", "no", "unknown"]},
        "escalation_reason": {"type": "string", "enum": [""] + REASONS},
        "cited_doc_ids": {"type": "array", "items": {"type": "string"}},
        "staff_reply": {"type": "string"},
    },
    "required": ["intent", "item_id", "allergens_asked", "allergens_on_sheet", "topic", "equipment_type", "action",
                 "value", "escalation_reason", "cited_doc_ids", "staff_reply"],
    "additionalProperties": False,
}


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader: KEY=VALUE lines; existing environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value and not os.environ.get(key.strip()):
            os.environ[key.strip()] = value


class ResponseCache:
    """Append-only JSONL file: request hash -> parsed answer + usage."""

    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        self.data = {}
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.data[rec["key"]] = rec

    def get(self, key):
        return self.data.get(key)

    def put(self, rec):
        self.data[rec["key"]] = rec
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")


class RagAssistant(BaselineAssistant):
    """Retrieval + Claude + code checks + the baseline's escalation rule.

    escalation=False gives the "Claude alone" ablation (Claude may still escalate
    by itself; the rule just does not override it).
    """

    def __init__(self, world, escalation: bool = True, client=None, model: str | None = None,
                 effort: str = "low", k: int = 6, cache_path: Path | None = DEFAULT_CACHE, repeat: int = 0,
                 offline: bool = False):
        # The LLM identifies the dish, so the keyword item-confirmation threshold is not used.
        super().__init__(world, escalation=escalation, min_item_score=0.0)
        self.model = model or os.environ.get("KITCHENASSIST_MODEL", DEFAULT_MODEL)
        self.effort, self.k, self.repeat, self.offline = effort, k, repeat, offline
        self.cache = ResponseCache(cache_path)
        self._client = client
        self.calls = 0           # paid API calls made by this instance
        self.usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}

    # ------------------------------------------------------------ retrieval --
    def context(self, question: str):
        w = self.world
        hits = self.retriever.search(question.lower(), k=self.k)
        docs = {h.doc["id"]: h.doc for h in hits}
        scores = {h.doc["id"]: h.score for h in hits}
        items = [d["item_id"] for d in docs.values() if d["kind"] == "sheet"]
        for iid in list(items):                       # dishes sharing contact equipment
            for other in w.contact_neighbors(iid):
                docs.setdefault(f"SHEET-{other}", next(d for d in w.docs if d["id"] == f"SHEET-{other}"))
        if items:
            eq = next(d for d in w.docs if d["kind"] == "equipment")
            docs.setdefault(eq["id"], eq)
        shown = {d["item_id"] for d in docs.values() if d["kind"] == "sheet"}
        log = [e for e in w.changelog if e["item_id"] in shown]
        return list(docs.values()), log, scores

    @staticmethod
    def user_message(question: str, docs: list, log: list) -> str:
        parts = [f"Staff question: {question}", "", "Retrieved documents:"]
        for d in docs:
            parts.append(f"--- [{d['id']}] ---\n{d['text']}")
        parts.append("")
        parts.append("Change log entries for the dishes above (newest last):")
        if log:
            for e in sorted(log, key=lambda e: e["date"]):
                parts.append(f"- {e['date']} {e['item_id']} {e['type']}: {e['description']}")
        else:
            parts.append("- (none)")
        return "\n".join(parts)

    # --------------------------------------------------------------- Claude --
    def _client_or_raise(self):
        if self._client is None:
            load_dotenv()
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("No ANTHROPIC_API_KEY. Put it in kitchenassist/.env (see .env.example).")
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def ask_claude(self, question: str, docs: list, log: list) -> dict:
        user = self.user_message(question, docs, log)
        key = hashlib.sha256(json.dumps([PROMPT_VERSION, self.model, self.effort, self.repeat, SYSTEM_PROMPT, user])
                             .encode("utf-8")).hexdigest()
        hit = self.cache.get(key)
        if hit:
            return hit
        if self.offline:
            raise LookupError("not in cache (offline mode)")
        resp = self._client_or_raise().beta.messages.create(
            model=self.model,
            max_tokens=4000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        )
        self.calls += 1
        u = resp.usage
        usage = {"input": u.input_tokens or 0, "output": u.output_tokens or 0,
                 "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0}
        for k_, v in usage.items():
            self.usage[k_] += v
        rec = {"key": key, "question": question, "model_requested": self.model, "model_served": resp.model,
               "repeat": self.repeat, "stop_reason": resp.stop_reason, "usage": usage, "answer": None}
        if resp.stop_reason == "end_turn":
            text = next((b.text for b in resp.content if b.type == "text"), "")
            try:
                rec["answer"] = json.loads(text)
            except json.JSONDecodeError:
                rec["answer"] = None
        self.cache.put(rec)
        return rec

    def cost_usd(self) -> float:
        pin, pout = PRICES.get(self.model, PRICES[DEFAULT_MODEL])
        u = self.usage
        return (u["input"] * pin + u["cache_write"] * pin * 1.25 + u["cache_read"] * pin * 0.1
                + u["output"] * pout) / 1e6

    # --------------------------------------------------------------- answer --
    def _answer_layer(self, q: str, qid: str) -> Prediction:
        docs, log, scores = self.context(q)
        try:
            rec = self.ask_claude(self._question_text, docs, log)
        except LookupError:   # offline mode and no saved response for this question
            return Prediction(qid, "escalate", "", "missing", "na", "", "unknown", llm_flags="not_cached")
        a = rec.get("answer")
        flags = []
        if a is None:
            flags.append(f"no_answer:{rec.get('stop_reason')}")
            return Prediction(qid, "escalate", "", "missing", "na", "", "unknown", llm_flags=";".join(flags))

        given = {d["id"] for d in docs}
        cited = [c for c in a["cited_doc_ids"]]
        bad = [c for c in cited if c not in given]
        intent = a["intent"]
        iid = a["item_id"].strip().upper() or None
        sheet_ids = {d["item_id"] for d in docs if d["kind"] == "sheet"}
        if iid and iid not in sheet_ids:
            flags.append(f"item_not_retrieved:{iid}")
            iid = None

        p = Prediction(qid, a["action"], a["value"], a["escalation_reason"] if a["action"] == "escalate" else "",
                       "na", "", intent, iid, a["topic"] or None, list(a["allergens_asked"]),
                       [c for c in cited if c in given], 0.0, item_confirmed=bool(iid),
                       llm_reply=a["staff_reply"], found=list(a["allergens_on_sheet"]),
                       model_served=rec.get("model_served", ""))

        if bad:
            flags.append("invalid_citation:" + ",".join(bad))
        if p.action == "escalate":
            p.value = ""
            if p.reason not in REASON_TEXT:
                p.reason = "missing"
        elif bad or (intent in ("allergen", "halal", "kosher", "equipment") and not iid):
            # Claude answered without a valid document behind it: must cite or escalate.
            p.action, p.value, p.reason = "escalate", "", "missing"
        elif intent == "allergen":
            p.polarity = "unsafe" if p.value == "contains" else "safe"
            if p.value not in ("contains", "not_listed"):
                p.action, p.value, p.reason = "escalate", "", "missing"
        elif intent in ("halal", "kosher"):
            p.polarity = {"yes": "safe", "no": "unsafe"}.get(p.value, "unknown")
        elif intent == "equipment":
            eq_type = a["equipment_type"] or None
            eqs = [e for e in self.world.items[iid]["equipment"]
                   if (eq_type is None and self.world.equipment[e]["contact"]) or self.world.equipment[e]["type"] == eq_type]
            p.value = "|".join(eqs)
        elif intent == "sop":
            src = next((c for c in p.sources if p.topic and p.topic in next(d for d in docs if d["id"] == c)["topics"]),
                       None)
            if src:
                p.sources = [src] + [c for c in p.sources if c != src]
                p.value = next(d for d in docs if d["id"] == src)["topics"][p.topic]
            else:   # no cited document states this rule: must cite or escalate
                p.action, p.value, p.reason = "escalate", "", "missing"
        else:  # unknown intent but Claude answered anyway
            p.action, p.value, p.reason = "escalate", "", "missing"

        if iid and intent in ("allergen", "halal", "kosher", "equipment"):
            # (for SOP questions the cited SOP must stay first: the escalation rule checks sources[0])
            p.sources = list(dict.fromkeys([f"SHEET-{iid}"] + p.sources))
            p.retrieval_score = scores.get(f"SHEET-{iid}", 0.0)
        p.llm_flags = ";".join(flags)
        return p

    def answer(self, question: str, qid: str = "") -> Prediction:
        q = question.lower()
        self._question_text = question
        pred = self._answer_layer(q, qid)
        pred.pre_override_action = pred.action
        # The rule only checks ANSWERS; an escalation Claude already made keeps its own reason.
        if self.escalation and pred.action == "answer":
            self._escalation_rule(q, pred)
        pred.text = self._render(pred)
        return pred

    def _render(self, p: Prediction) -> str:
        # Allergen "contains" answers quote what CLAUDE said the sheet lists, so the
        # unsupported-claim check in evaluate.py measures Claude's faithfulness.
        if p.action == "answer" and p.intent == "allergen" and p.value == "contains" and p.item_id:
            sh = self.world.sheet(p.item_id)
            name = self.world.items[p.item_id]["name"]
            found = p.found or p.allergens
            rest = [x for x in p.allergens if x not in found]
            text = (f"Yes. The {name} contains {', '.join(ALLERGEN_LABEL[x] for x in found)} according to its "
                    f"ingredient sheet (sheet {sh['version']}, updated {sh['last_updated']}).")
            if rest:
                text += f" The sheet does not list {', '.join(ALLERGEN_LABEL[x] for x in rest)}."
            return f"{text} [{', '.join(p.sources)}]"
        return super()._render(p)
