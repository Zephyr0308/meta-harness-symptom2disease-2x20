"""Consensus-Primed Commit - surface the retrieval consensus as decision support.

Builds on the corroboration-gated commit layer (snap to the learned label set;
hedges kept by retrieval order; unusable generations fall back to plurality; and a
corroboration gate that defers an off-manifold answer to the nearest precedent).

Novel mechanism vs the frontier: it changes the PROMPT ARCHITECTURE. Instead of
handing the model k raw demonstrations and leaving it to reconstruct the aggregate
signal from them, this system computes an explicit CONSENSUS SUMMARY of the
retrieved neighbourhood - the tally of recorded answers among the nearest cases -
and injects it as a compact decision-support block. When the two leading
candidates are closely matched (a confusable pair), it explicitly flags the tie so
the model concentrates on the distinguishing evidence rather than defaulting.

Motivation: offline analysis of the frontier's errors shows a recurring pattern -
the model commits to a minority class while the neighbourhood consensus points to
the correct, clinically-adjacent alternative; the model has to infer that
consensus from many verbose, boilerplate-heavy demonstrations and often
under-weights it. Surfacing the consensus explicitly (as evidence to WEIGH, not a
command - the model still beats blind majority voting, so the prompt keeps the
model's judgement primary and uses the summary mainly to break genuine ties)
targets exactly those confusable-pair errors without any extra LLM calls. The
summary is computed purely from ground-truth retrieval counts; nothing about any
dataset is hardcoded.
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
solved cases retrieved from past experience - the closest matches appear first. \
Use them as evidence.

{examples_section}
{consensus_section}
**Problem:**
{input}

**Instructions:**
- Compare the problem to the retrieved cases and follow the pattern of the closest matches.
- Treat the specific details of the problem as your primary evidence. The precedent \
summary reflects surface similarity of past cases; use it mainly to break a genuine \
tie between closely-matched candidates, not to override clear evidence.
- Think briefly, then commit to one answer.
- "final_answer" must be a concise answer only (no explanation, no extra words).

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
TOKEN_RE = re.compile(r"[a-z0-9]+")


class ConsensusPrimedCommit(MemorySystem):
    """TF-IDF k-NN few-shot + explicit consensus priming + corroboration-gated commit."""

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

    def _consensus_block(self, neighbors: list[dict[str, str]]) -> str:
        """Explicit decision-support summary of the retrieved neighbourhood.

        Reports the tally of recorded answers among the nearest cases and, when the
        two leading candidates are closely matched, flags the confusable tie. The
        model is asked to weigh this (not obey it), so it can still pick a minority
        label when the specific evidence warrants. General: counts come from the
        retrieved ground-truth labels only.
        """
        if not neighbors:
            return ""
        labels = [n["target"] for n in neighbors]
        counts: Counter = Counter(self._norm(l) for l in labels)
        # canonical display form (first-seen surface form), ordered by count then
        # by nearest-first appearance so ties break toward the closest case.
        canon: dict[str, str] = {}
        first_pos: dict[str, int] = {}
        for pos, l in enumerate(labels):
            nl = self._norm(l)
            if nl not in canon:
                canon[nl] = l
                first_pos[nl] = pos
        ranked = sorted(counts, key=lambda nl: (-counts[nl], first_pos[nl]))
        tally = ", ".join(f"{canon[nl]} (x{counts[nl]})" for nl in ranked)
        lines = [
            "**Retrieved precedent summary:**",
            f"Among the {len(labels)} most similar past cases, the recorded answers "
            f"were: {tally}.",
        ]
        # Confusable-tie callout: top two candidates within one count of each other.
        if len(ranked) >= 2 and counts[ranked[1]] >= 2 and (
            counts[ranked[0]] - counts[ranked[1]] <= 1
        ):
            a, b = canon[ranked[0]], canon[ranked[1]]
            lines.append(
                f"The two leading candidates ({a} and {b}) are closely matched here "
                f"- focus on the details that distinguish them before choosing."
            )
        return "\n".join(lines) + "\n"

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
        """Commit to a single label. Returns (final_label, mode)."""
        labels = [n["target"] for n in neighbors]
        lab, subs = self._snap(raw_answer)
        if lab is not None:
            # Corroboration gate: keep the answer only if a neighbour supports it;
            # an off-manifold label (zero neighbourhood support) defers to the
            # nearest precedent. Corroborated minority answers are always kept.
            if any(self._norm(l) == self._norm(lab) for l in labels):
                return lab, "model"
            if labels:
                return labels[0], "veto"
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
        consensus = self._consensus_block(neighbors)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(neighbors),
            consensus_section=(consensus + "\n" if consensus else ""),
            input=input,
        )
        response = self.call_llm(prompt)
        raw = extract_json_field(response, "final_answer")
        final, mode = self._resolve(raw, neighbors)
        return final, {
            "full_response": response,
            "raw_answer": raw,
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
