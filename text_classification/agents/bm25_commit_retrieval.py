"""BM25-Commit Retrieval - Okapi BM25 ranking over boilerplate-stripped payloads.

The frontier (guarded_commit_retrieval) ranks stored cases by TF-IDF *cosine* over
the whole stored input, shows the k nearest as flat demonstrations, and applies a
retrieval-grounded answer-commitment layer. Offline leave-one-out analysis exposed
two weaknesses of that ranker:
  * every stored input wraps a short unique payload in a long corpus-constant task
    template; the shared tokens still enter the cosine vector and dilute the signal;
  * cosine over raw counts has no term-frequency saturation and no document-length
    normalisation, so the ranking is noisier than necessary.

Novel mechanism vs base: the RETRIEVAL SCORING FUNCTION. Ranking uses Okapi BM25 -
a probabilistic ranker with term-frequency saturation (k1), document-length
normalisation (b), and an IDF that collapses toward zero for tokens present in
(almost) every document. Scores are computed over the *payload*: the stored inputs'
longest common prefix/suffix is detected generically and removed for the vectors
ONLY. The DEMONSTRATIONS stay byte-for-byte identical to the frontier (full stored
input, flat nearest-first) and the guarded answer-commitment layer is unchanged, so
only WHICH neighbours are chosen differs. Fully general: affixes and the label set
are learned from data; nothing about any dataset is hardcoded.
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


class Bm25CommitRetrieval(MemorySystem):
    """Okapi-BM25 few-shot retrieval (payload-scored) + guarded answer commitment."""

    def __init__(self, llm: LLMCallable, k: int = 8, k1: float = 1.5, b: float = 0.75):
        super().__init__(llm)
        self.k = k
        self.k1 = k1  # term-frequency saturation
        self.b = b  # document-length normalisation strength
        self.examples: list[dict[str, str]] = []
        # Learned label vocabulary (general; populated from ground-truth).
        self._labels: list[str] = []
        self._label_norm: dict[str, str] = {}
        # Derived BM25 index (rebuilt lazily when the example set changes).
        self._lock = threading.Lock()
        self._index_n = -1
        self._prefix = ""  # generically-detected shared boilerplate (vectors only)
        self._suffix = ""
        self._idf: dict[str, float] = {}
        self._dl: np.ndarray | None = None  # per-doc payload token counts
        self._avgdl = 0.0
        self._postings: dict[str, list[tuple[int, int]]] = {}

    # --- payload isolation (boilerplate detected generically, vectors only) --
    def _tok(self, text: str) -> list[str]:
        return TOKEN_RE.findall(text.lower())

    def _affixes(self) -> tuple[str, str]:
        """Longest common prefix/suffix over stored inputs (LCP of min & max)."""
        texts = [e["input"] for e in self.examples]
        if len(texts) < 2:
            return "", ""

        def lcp(strs: list[str]) -> str:
            lo, hi = min(strs), max(strs)
            n = 0
            while n < len(lo) and n < len(hi) and lo[n] == hi[n]:
                n += 1
            return lo[:n]

        prefix = lcp(texts)
        suffix = lcp([t[::-1] for t in texts])[::-1]
        return prefix, suffix

    def _payload(self, text: str) -> str:
        t = text
        if self._prefix and t.startswith(self._prefix):
            t = t[len(self._prefix):]
        if self._suffix and t.endswith(self._suffix):
            t = t[: len(t) - len(self._suffix)]
        return t if t.strip() else text

    # --- BM25 index ----------------------------------------------------------
    def _build_index(self) -> None:
        self._prefix, self._suffix = self._affixes()
        toks = [self._tok(self._payload(e["input"])) for e in self.examples]
        n = len(toks)
        df: Counter = Counter()
        for t in toks:
            for w in set(t):
                df[w] += 1
        # BM25 IDF with +1 inside the log => always > 0 and ~0 for tokens present
        # in nearly every document (residual boilerplate self-cancels in ranking).
        self._idf = {
            w: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()
        }
        dl = np.array([len(t) for t in toks], dtype=np.float32)
        self._dl = dl
        self._avgdl = float(dl.mean()) if n else 0.0
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for d, t in enumerate(toks):
            for w, f in Counter(t).items():
                postings[w].append((d, f))
        self._postings = postings
        self._index_n = n

    def _ensure_index(self) -> None:
        with self._lock:
            if self._index_n != len(self.examples) and self.examples:
                self._build_index()

    def _retrieve(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        self._ensure_index()
        n = len(self.examples)
        scores = np.zeros(n, dtype=np.float32)
        k1, b, avgdl = self.k1, self.b, self._avgdl
        for w in set(self._tok(self._payload(query))):
            iw = self._idf.get(w)
            if iw is None:
                continue
            for d, f in self._postings.get(w, ()):  # only docs containing w
                norm = 1.0 - b + b * (self._dl[d] / avgdl if avgdl else 1.0)
                scores[d] += iw * (f * (k1 + 1.0)) / (f + k1 * norm)
        order = np.argsort(-scores)[: self.k]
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
        # substring containment either direction ("asthma" <-> "bronchial asthma",
        # or a label embedded inside a tagged / verbose answer)
        subs = [
            canon
            for nlab, canon in self._label_norm.items()
            if nlab and (nlab in key or key in nlab)
        ]
        if not subs:  # acronym match ("uti" -> "urinary tract infection")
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
        self._index_n = -1
        self._prefix = ""
        self._suffix = ""
        self._idf = {}
        self._postings = {}
        self._dl = None
