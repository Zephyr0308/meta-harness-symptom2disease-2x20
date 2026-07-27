"""Dual-Hypothesis Reconciliation - surface the case-vs-knowledge tension in one call.

Same TF-IDF k-NN retrieval and flat nearest-first demonstrations as the frontier,
but a NEW prompt architecture that changes how the model reasons.

Motivation (offline-grounded): reconstructing the frontier's validation run shows
that a demonstration-grounded answer and a demonstration-free (pure model-knowledge)
answer are COMPLEMENTARY - each is right on cases the other misses, and
the model's errors concentrate exactly where the two would disagree. The frontier
collapses this into a single case-following pass, so when the nearest cases point one
way but domain knowledge points another, the tension is never made explicit and the
model silently over-anchors to whichever signal the flat prompt emphasises.

Novel mechanism: instead of asking for one answer, a SINGLE generation is asked to
produce two named hypotheses and then reconcile them:
  1. case_hypothesis      - the answer best supported by the retrieved cases;
  2. knowledge_hypothesis - the answer from the model's own expertise, ignoring
                            the cases;
  3. final_answer         - a reconciliation that DEFAULTS to the case hypothesis
                            (retrieval is the stronger signal on average) and only
                            departs from it when the specific problem details clearly
                            contradict the retrieved precedents.
Making both hypotheses explicit lets the model weigh them deliberately in one pass
(no extra LLM calls), rather than reconstructing the trade-off implicitly.

Because the reconciled answer is deliberately allowed to leave the retrieved
neighbourhood when knowledge overrides, the corroboration/off-manifold veto is NOT
applied here (it would undo the mechanism); the commit layer only snaps the final
answer to the learned label set and resolves hedges / unusable generations. Fully
general: labels come from ground-truth retrieval; nothing dataset-specific is added.
"""

import json
import math
import re
import threading
from collections import Counter
from typing import Any

import numpy as np

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """Solve the problem below. The examples are the most relevant \
solved cases retrieved from past experience - the closest matches appear first.

{examples_section}

**Problem:**
{input}

**Instructions:**
Reason in two steps, then reconcile:
- "case_hypothesis": the single answer best supported by the retrieved cases above \
(follow the closest matches).
- "knowledge_hypothesis": the single answer you would give from your own expertise \
alone, ignoring the retrieved cases.
- "final_answer": choose between them. DEFAULT to case_hypothesis, because the \
retrieved cases are usually the stronger evidence. Only switch to \
knowledge_hypothesis when the specific details of the problem clearly contradict the \
retrieved cases (e.g. the closest cases are only loosely related). \
It must be a concise answer only (no explanation, no extra words).

{{"case_hypothesis": "[...]", "knowledge_hypothesis": "[...]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
TOKEN_RE = re.compile(r"[a-z0-9]+")


class DualHypothesisReconciliation(MemorySystem):
    """TF-IDF k-NN few-shot + explicit case-vs-knowledge reconciliation in one call."""

    def __init__(self, llm: LLMCallable, k: int = 8):
        super().__init__(llm)
        self.k = k
        self.examples: list[dict[str, str]] = []
        # Learned label vocabulary (general; populated from ground-truth).
        self._labels: list[str] = []
        self._label_norm: dict[str, str] = {}
        # Derived index (rebuilt lazily when the example set changes).
        self._lock = threading.Lock()
        self._index_n = -1
        self._vocab: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._mat: np.ndarray | None = None

    # --- TF-IDF vector space -------------------------------------------------
    def _tok(self, text: str) -> list[str]:
        return TOKEN_RE.findall(text.lower())

    def _build_index(self) -> None:
        texts = [e["input"] for e in self.examples]
        toks = [self._tok(t) for t in texts]
        df: Counter = Counter()
        for t in toks:
            for w in set(t):
                df[w] += 1
        n = len(toks)
        self._idf = {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in df.items()}
        self._vocab = {w: i for i, w in enumerate(self._idf)}
        mat = np.zeros((n, len(self._vocab)), dtype=np.float32)
        for r, t in enumerate(toks):
            for w, c in Counter(t).items():
                mat[r, self._vocab[w]] = (1.0 + math.log(c)) * self._idf[w]
            norm = np.linalg.norm(mat[r])
            if norm > 0:
                mat[r] /= norm
        self._mat = mat
        self._index_n = n

    def _vectorize(self, text: str) -> np.ndarray:
        v = np.zeros(len(self._vocab), dtype=np.float32)
        for w, c in Counter(self._tok(text)).items():
            j = self._vocab.get(w)
            if j is not None:
                v[j] = (1.0 + math.log(c)) * self._idf[w]
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def _ensure_index(self) -> None:
        with self._lock:
            if self._mat is None or self._index_n != len(self.examples):
                if self.examples:
                    self._build_index()

    def _retrieve(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        self._ensure_index()
        sims = self._mat @ self._vectorize(query)
        order = np.argsort(-sims)[: self.k]
        return [self.examples[int(i)] for i in order]

    def _format(self, neighbors: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in neighbors:
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    # --- label vocabulary + answer commitment (the new mechanism) ------------
    @staticmethod
    def _norm(s: str) -> str:
        s = str(s).lower().strip()
        s = re.sub(r"\s+", " ", s)
        return re.sub(r"[.!?]+$", "", s)

    def _snap(self, ans: str) -> tuple[str | None, list[str]]:
        """Map a raw answer onto the learned label set.

        Returns (unique_label_or_None, all_matched_labels): a unique match is a
        confident single label; several matches signal a hedge to arbitrate by
        retrieval; no match signals an unusable generation.
        """
        key = self._norm(ans)
        if not key:
            return None, []
        if key in self._label_norm:  # exact canonical answer -> never overridden
            return self._label_norm[key], [self._label_norm[key]]
        # substring containment either direction (short form <-> full label, or a
        # label embedded inside a tagged / verbose answer)
        subs = [
            canon
            for nlab, canon in self._label_norm.items()
            if nlab and (nlab in key or key in nlab)
        ]
        if not subs:  # acronym match (initials of a multi-word label)
            for nlab, canon in self._label_norm.items():
                parts = nlab.split()
                if len(parts) > 1 and key == "".join(p[0] for p in parts):
                    subs.append(canon)
        subs = list(dict.fromkeys(subs))  # dedupe, keep order
        if len(subs) == 1:
            return subs[0], subs
        return None, subs

    def _resolve(
        self, raw_answer: str, neighbors: list[dict[str, str]]
    ) -> tuple[str, str]:
        """Commit to a single label. Returns (final_label, mode).

        Guarded-style (NO corroboration/off-manifold veto): the reconciled answer is
        deliberately allowed to leave the retrieved neighbourhood when the model's
        knowledge hypothesis overrides, so a valid single-label answer is always kept
        even if no neighbour supports it. Only hedges and unusable generations are
        arbitrated by the retrieval order.
        """
        labels = [n["target"] for n in neighbors]
        lab, subs = self._snap(raw_answer)
        if lab is not None:
            return lab, "model"
        # Hedge: keep the candidate that is nearest in the retrieval order.
        if subs:
            sub_norm = {self._norm(s) for s in subs}
            for l in labels:  # neighbors are nearest-first
                if self._norm(l) in sub_norm:
                    return l, "hedge"
            return subs[0], "hedge"
        # Unusable generation: commit to the nearest-first plurality label.
        if labels:
            cnt = Counter(labels)
            mx = max(cnt.values())
            for l in labels:  # nearest-first tie-break
                if cnt[l] == mx:
                    return l, "fallback"
        return raw_answer.strip(), "model"

    # --- MemorySystem API ----------------------------------------------------
    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        neighbors = self._retrieve(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(neighbors), input=input
        )
        response = self.call_llm(prompt)
        raw = extract_json_field(response, "final_answer")
        case_h = extract_json_field(response, "case_hypothesis")
        know_h = extract_json_field(response, "knowledge_hypothesis")
        # Fallback: if the model emitted no usable final_answer, fall back to its
        # case hypothesis (the safer, retrieval-grounded signal) before committing.
        if not raw.strip() and case_h.strip():
            raw = case_h
        final, mode = self._resolve(raw, neighbors)
        return final, {
            "full_response": response,
            "raw_answer": raw,
            "case_hypothesis": case_h,
            "knowledge_hypothesis": know_h,
            "resolution": mode,
            "num_retrieved": len(neighbors),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            lab = r["ground_truth"]
            nlab = self._norm(lab)
            if nlab not in self._label_norm:
                self._labels.append(lab)
                self._label_norm[nlab] = lab
        # Index is rebuilt lazily on next predict (count mismatch triggers it).

    def get_context_length(self) -> int:
        return len(self._format(self.examples[: self.k]))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "k": self.k}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.k = data.get("k", self.k)
        self._labels = []
        self._label_norm = {}
        for e in self.examples:
            lab = e["target"]
            nlab = self._norm(lab)
            if nlab not in self._label_norm:
                self._labels.append(lab)
                self._label_norm[nlab] = lab
        self._mat = None
        self._index_n = -1
