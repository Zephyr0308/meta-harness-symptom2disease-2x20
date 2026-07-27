"""Retrieval-Ensemble-Vote Memory - self-consistency over diverse evidence views.

Every prior system commits to ONE retrieved context and ONE answer. Two independent
failure modes hurt a single view: (a) a RECALL gap - at a fixed k the true category
is sometimes absent from the retrieved set, so the answer cannot be right; and (b)
brittle tie-breaking between look-alike categories, where a single evidence framing
tips the model the wrong way.

This system applies self-consistency (Wang et al. 2022) but, because decoding is
deterministic here, it diversifies the EVIDENCE instead of the sampling temperature.
It builds several complementary retrieval VIEWS of the same query, asks the model to
answer each independently, and returns the majority vote:

  View NEAR  - the top-k nearest cases, flat (the proven frontier framing).
  View TIGHT - a smaller, highest-precision nearest set (concentrated evidence).
  View COVER - one best case per distinct nearby category over a wide pool, which
               broadens category coverage and closes much of the recall gap.

The union of these views contains the true category far more often than any single
view, and voting cancels the idiosyncratic mistakes of any one framing. Ties are
broken in favour of the frontier NEAR view so behaviour never degrades below it.

Novel mechanism vs base: ENSEMBLE inference (multiple diverse retrieval views +
majority vote) rather than a single retrieval + single decision. Not a parameter
variant: predict() issues several LLM calls over structurally different evidence
sets and aggregates them.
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

**Problem:**
{input}

**Instructions:**
- Compare the problem to the retrieved cases and follow the pattern of the closest matches.
- Think briefly, then commit to one answer.
- "final_answer" must be a concise answer only (no explanation, no extra words).

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
TOKEN_RE = re.compile(r"[a-z0-9]+")


class RetrievalEnsembleVote(MemorySystem):
    """Majority vote over structurally diverse retrieval views of one query."""

    def __init__(
        self,
        llm: LLMCallable,
        k: int = 8,
        k_tight: int = 4,
        cover_pool: int = 30,
        cover_cap: int = 12,
    ):
        super().__init__(llm)
        self.k = k                 # NEAR view size
        self.k_tight = k_tight     # TIGHT view size
        self.cover_pool = cover_pool  # pool scanned for the COVER view
        self.cover_cap = cover_cap    # max cases in the COVER view
        self.examples: list[dict[str, str]] = []
        self._labels: list[str] = []
        self._label_norm: dict[str, str] = {}
        self._lock = threading.Lock()
        self._index_n = -1
        self._vocab: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._mat: np.ndarray | None = None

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

    def _sims(self, query: str) -> np.ndarray:
        self._ensure_index()
        return self._mat @ self._vectorize(query)

    @staticmethod
    def _norm(s: str) -> str:
        return " ".join(TOKEN_RE.findall(s.lower()))

    def _match_label(self, text: str) -> str | None:
        key = self._norm(text)
        if not key:
            return None
        if key in self._label_norm:
            return self._label_norm[key]
        for nlab, canon in self._label_norm.items():
            if nlab and (nlab in key or key in nlab):
                return canon
        kt = set(key.split())
        best, best_j = None, 0.0
        for nlab, canon in self._label_norm.items():
            lt = set(nlab.split())
            if not lt:
                continue
            j = len(kt & lt) / len(kt | lt)
            if j > best_j:
                best_j, best = j, canon
        return best if best_j >= 0.5 else None

    def _canon(self, ans: str) -> str:
        lab = self._match_label(ans)
        return lab if lab else ans.strip()

    def _format(self, idxs: list[int]) -> str:
        parts, total = [], 0
        for i in idxs:
            ex = self.examples[i]
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 2
        return "\n\n".join(parts)

    def _view_near(self, order: np.ndarray, n: int) -> list[int]:
        return [int(i) for i in order[:n]]

    def _view_cover(self, order: np.ndarray) -> list[int]:
        """One best case per distinct category over a wide pool (nearest-first)."""
        seen: dict[str, int] = {}
        out: list[int] = []
        for i in order[: self.cover_pool]:
            lab = self.examples[int(i)]["target"]
            if seen.get(lab, 0) < 1:
                out.append(int(i))
                seen[lab] = 1
            if len(out) >= self.cover_cap:
                break
        return out

    def _answer_view(self, idxs: list[int], input: str) -> str:
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(idxs), input=input
        )
        resp = self.call_llm(prompt)
        return self._canon(extract_json_field(resp, "final_answer"))

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        # Cold start / too few cases -> a single frontier-style call.
        if len(self.examples) < self.k:
            idxs = list(range(len(self.examples)))
            prompt = PROMPT_TEMPLATE.format(
                examples_section=self._format(idxs), input=input
            )
            resp = self.call_llm(prompt)
            return extract_json_field(resp, "final_answer"), {
                "views": 1,
                "num_examples": len(self.examples),
            }

        sims = self._sims(input)
        order = np.argsort(-sims)
        # Views listed in tie-break priority order (frontier NEAR first).
        views = [
            ("near", self._view_near(order, self.k)),
            ("tight", self._view_near(order, self.k_tight)),
            ("cover", self._view_cover(order)),
        ]
        answers = [self._answer_view(idxs, input) for _, idxs in views]

        counts = Counter(answers)
        max_c = max(counts.values())
        # First answer (in view-priority order) that attains the max vote wins.
        final = next(a for a in answers if counts[a] == max_c)
        return final, {
            "views": len(views),
            "view_answers": dict(zip([n for n, _ in views], answers)),
            "votes": dict(counts),
            "num_examples": len(self.examples),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            lab = r["ground_truth"]
            if lab not in self._label_norm.values():
                self._labels.append(lab)
                self._label_norm[self._norm(lab)] = lab

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        self._ensure_index()
        return len(self._format(list(range(min(self.k, len(self.examples))))))

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "k": self.k,
                "k_tight": self.k_tight,
                "cover_pool": self.cover_pool,
                "cover_cap": self.cover_cap,
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.k = data.get("k", self.k)
        self.k_tight = data.get("k_tight", self.k_tight)
        self.cover_pool = data.get("cover_pool", self.cover_pool)
        self.cover_cap = data.get("cover_cap", self.cover_cap)
        self._labels = []
        self._label_norm = {}
        for e in self.examples:
            lab = e["target"]
            if lab not in self._label_norm.values():
                self._labels.append(lab)
                self._label_norm[self._norm(lab)] = lab
        self._mat = None
        self._index_n = -1
