"""Differential-Retrieval Memory - diversity-aware contrastive demonstration selection.

The winning few-shot retriever picks the top-k demonstrations by raw TF-IDF cosine
similarity. On fine-grained tasks that neighbourhood is frequently dominated by
near-duplicate cases of a single (sometimes wrong) category, so the model never sees
the competing look-alike categories it must rule out. This system changes the
SELECTION ALGORITHM: it uses Maximal Marginal Relevance (MMR) to pick cases that are
each relevant to the query yet mutually diverse, then GROUPS the survivors by their
label into a labelled "differential" panel so the model can contrast the leading
candidate categories side by side.

Two further, general (not dataset-specific) mechanism changes vs the base:
- Vector space: tokens that appear in almost every stored case are treated as corpus
  boilerplate and dropped, so similarity reflects the query-specific content rather
  than shared template text.
- Presentation: cases are organised by candidate category (contrast) instead of a
  flat most-similar-first list.

Novel mechanism vs base: SELECTION ALGORITHM (MMR diversity instead of top-k) plus a
contrastive-panel PROMPT ARCHITECTURE.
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

PROMPT_TEMPLATE = """Solve the problem below. The reference cases are the closest \
solved cases from past experience, grouped by the candidate category they belong to. \
The leading candidate categories appear first, and look-alike categories are shown \
together so you can tell them apart.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Weigh the problem against EACH candidate category's cases; decide which category's cases match most specifically.
- When two categories look similar, focus on the details that separate them.
- Think briefly, then commit to one answer.
- "final_answer" must be the exact category name, nothing else.

{{"reasoning": "[contrast the candidate categories, then justify]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
TOKEN_RE = re.compile(r"[a-z0-9]+")


class DifferentialRetrieval(MemorySystem):
    """Few-shot memory using MMR diversity selection + a contrastive category panel."""

    def __init__(
        self,
        llm: LLMCallable,
        k: int = 8,
        lam: float = 0.7,
        pool: int = 40,
        df_ratio: float = 0.5,
    ):
        super().__init__(llm)
        self.k = k
        self.lam = lam  # MMR trade-off: relevance vs diversity
        self.pool = pool  # candidate pool size fed to MMR
        self.df_ratio = df_ratio  # drop tokens present in >= df_ratio of cases
        self.examples: list[dict[str, str]] = []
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
        # Drop near-universal boilerplate tokens (general corpus-stopword rule).
        cutoff = self.df_ratio * n
        kept = {w for w, c in df.items() if c < cutoff} if n >= 8 else set(df)
        if not kept:  # never wipe the vocabulary out
            kept = set(df)
        self._idf = {w: math.log((n + 1) / (df[w] + 1)) + 1.0 for w in kept}
        self._vocab = {w: i for i, w in enumerate(self._idf)}
        mat = np.zeros((n, len(self._vocab)), dtype=np.float32)
        for r, t in enumerate(toks):
            for w, c in Counter(t).items():
                j = self._vocab.get(w)
                if j is not None:
                    mat[r, j] = (1.0 + math.log(c)) * self._idf[w]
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

    # --- MMR diversity selection ---------------------------------------------
    def _retrieve(self, query: str) -> list[int]:
        if not self.examples:
            return []
        self._ensure_index()
        sims = self._mat @ self._vectorize(query)
        pool = [int(i) for i in np.argsort(-sims)[: self.pool]]
        selected: list[int] = []
        while pool and len(selected) < self.k:
            best_j, best_score = pool[0], -1e18
            for j in pool:
                if selected:
                    div = float(max(self._mat[j] @ self._mat[s] for s in selected))
                else:
                    div = 0.0
                score = self.lam * float(sims[j]) - (1.0 - self.lam) * div
                if score > best_score:
                    best_score, best_j = score, j
            selected.append(best_j)
            pool.remove(best_j)
        return selected

    def _format(self, idxs: list[int]) -> str:
        # Group selected cases by label, ordering groups by their best (first) hit.
        groups: dict[str, list[int]] = defaultdict(list)
        order: list[str] = []
        for i in idxs:
            lab = self.examples[i]["target"]
            if lab not in groups:
                order.append(lab)
            groups[lab].append(i)
        blocks, total = [], 0
        for lab in order:
            lines = [f"### Candidate category: {lab}"]
            for i in groups[lab]:
                ex = self.examples[i]
                question = ex.get("raw_question", ex["input"])
                lines.append(f"Q: {question}\nA: {lab}")
            block = "\n".join(lines)
            if total + len(block) > MAX_CHARS:
                break
            blocks.append(block)
            total += len(block) + 2
        return "\n\n".join(blocks)

    # --- MemorySystem API ----------------------------------------------------
    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        idxs = self._retrieve(input)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=self._format(idxs), input=input
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_retrieved": len(idxs),
            "candidate_categories": sorted(
                {self.examples[i]["target"] for i in idxs}
            ),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        # Index is rebuilt lazily on next predict (count mismatch triggers it).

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
                "lam": self.lam,
                "pool": self.pool,
                "df_ratio": self.df_ratio,
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.k = data.get("k", self.k)
        self.lam = data.get("lam", self.lam)
        self.pool = data.get("pool", self.pool)
        self.df_ratio = data.get("df_ratio", self.df_ratio)
        self._mat = None
        self._index_n = -1
