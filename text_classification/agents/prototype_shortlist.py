"""Prototype-Shortlist Memory - class-centroid ranking + hypothesis verification.

Instead of a flat list of demonstrations, this system compresses each answer class
into a *prototype*: the TF-IDF centroid of its labeled examples plus the single most
representative example of that class. At inference it ranks classes by the query's
similarity to each centroid, presents the top-ranked classes as an ordered list of
"leading hypotheses" (each with its representative case), and asks the model to
verify and choose. The full answer space (already described in the problem) is kept
available, so the ranking acts as a soft prior rather than a hard filter - focusing
attention without capping recall.

Novel mechanism vs base: the MEMORY STRUCTURE (per-class prototypes rather than a
flat example pool) and the PROMPT ARCHITECTURE (a ranked hypothesis list to verify,
not a set of demonstrations to imitate).
"""

import json
import math
import re
import threading
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

PROMPT_TEMPLATE = """You are solving a problem. Below is a ranked list of the most \
likely answer categories, inferred from the most similar solved cases. Each shows a \
representative past case for that category.

**Problem:**
{input}

**Leading candidates (most similar first):**
{shortlist}

**Instructions:**
- Treat the ranking as a prior, not a rule. Check the problem against each candidate's representative case.
- Pick the single best answer. If none of the leading candidates truly fit, choose the more appropriate option from the full set described in the problem.
- "final_answer" must be a concise answer only (no explanation, no extra words).

{{"reasoning": "[compare the candidates and justify the choice]", "final_answer": "[chosen answer]"}}"""

EXEMPLAR_CHARS = 220
TOKEN_RE = re.compile(r"[a-z0-9]+")


class PrototypeShortlist(MemorySystem):
    """Ranks answer classes by centroid similarity, then verifies via the LLM."""

    def __init__(self, llm: LLMCallable, m: int = 6):
        super().__init__(llm)
        self.m = m
        self.examples: list[dict[str, str]] = []
        # Derived index (rebuilt lazily when the example set changes).
        self._lock = threading.Lock()
        self._index_n = -1
        self._vocab: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._classes: list[str] = []
        self._cent: np.ndarray | None = None
        self._protos: list[dict[str, str]] = []

    # --- TF-IDF vector space -------------------------------------------------
    def _tok(self, text: str) -> list[str]:
        return TOKEN_RE.findall(text.lower())

    def _vectorize(self, text: str) -> np.ndarray:
        v = np.zeros(len(self._vocab), dtype=np.float32)
        for w, c in Counter(self._tok(text)).items():
            j = self._vocab.get(w)
            if j is not None:
                v[j] = (1.0 + math.log(c)) * self._idf[w]
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def _build_index(self) -> None:
        toks = [self._tok(e["input"]) for e in self.examples]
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
        # Group example rows by class, build centroid + most-prototypical exemplar.
        by_class: dict[str, list[int]] = defaultdict(list)
        for i, ex in enumerate(self.examples):
            by_class[ex["target"]].append(i)
        classes, centroids, protos = [], [], []
        for label in sorted(by_class):
            idxs = by_class[label]
            centroid = mat[idxs].mean(axis=0)
            cnorm = np.linalg.norm(centroid)
            if cnorm > 0:
                centroid = centroid / cnorm
            best = idxs[int(np.argmax(mat[idxs] @ centroid))]
            classes.append(label)
            centroids.append(centroid)
            protos.append(self.examples[best])
        self._classes = classes
        self._cent = np.array(centroids, dtype=np.float32) if centroids else None
        self._protos = protos
        self._index_n = n

    def _ensure_index(self) -> None:
        with self._lock:
            if self._cent is None or self._index_n != len(self.examples):
                if self.examples:
                    self._build_index()

    def _rank(self, query: str) -> list[int]:
        if self._cent is None:
            return []
        sims = self._cent @ self._vectorize(query)
        return [int(i) for i in np.argsort(-sims)[: self.m]]

    def _format_shortlist(self, order: list[int]) -> str:
        lines = []
        for rank, i in enumerate(order, 1):
            ex = self._protos[i]
            case = ex.get("raw_question", ex["input"])[:EXEMPLAR_CHARS]
            lines.append(f"{rank}. {self._classes[i]}: representative case: {case}")
        return "\n".join(lines) if lines else "(no prior cases yet)"

    # --- MemorySystem API ----------------------------------------------------
    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._ensure_index()
        order = self._rank(input)
        prompt = PROMPT_TEMPLATE.format(
            input=input, shortlist=self._format_shortlist(order)
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_classes": len(self._classes),
            "shortlist": [self._classes[i] for i in order],
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        # Prototypes are rebuilt lazily on next predict (count mismatch triggers it).

    def get_context_length(self) -> int:
        self._ensure_index()
        return len(self._format_shortlist(list(range(min(self.m, len(self._classes))))))

    def get_state(self) -> str:
        return json.dumps({"examples": self.examples, "m": self.m}, indent=2)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.m = data.get("m", self.m)
        self._cent = None
        self._index_n = -1
