"""Subword-Ngram Retrieval - character n-gram matching over stripped payloads.

The frontier ranks stored cases by *word*-level TF-IDF cosine over the whole stored
input. Two failure modes of whole-word matching hurt a short free-text task: (a)
surface vocabulary mismatch - a query and a related case can share no whole-word
token when they use different word forms or near-synonyms - and (b) the long
corpus-constant task template dominates the token vector, diluting the payload.

Novel mechanism vs base: the RETRIEVAL FEATURE SPACE. Instead of whole-word tokens
this system represents each case as a bag of overlapping CHARACTER n-grams (lengths
3-5) drawn from the payload only (the stored inputs' longest common prefix/suffix is
detected generically and removed for the vectors ONLY). Subword features match
shared morphology and word fragments (a stem like "walk" is shared by
"walk"/"walking"/"walked"), so lexically-different-but-related descriptions retrieve
each other, and partial overlaps score instead of being all-or-nothing. Ranking is
TF-IDF cosine in
that subword space. The DEMONSTRATIONS remain byte-for-byte identical to the frontier
(full stored input, flat nearest-first) and the guarded answer-commitment layer is
kept, so only WHICH neighbours are chosen differs. Fully general: affixes, features,
and labels are all learned from data; nothing about any dataset is hardcoded.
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

CHAR_LO, CHAR_HI = 3, 5  # character n-gram lengths (inclusive)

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


class SubwordNgramRetrieval(MemorySystem):
    """Character n-gram TF-IDF few-shot retrieval + guarded answer commitment."""

    def __init__(self, llm: LLMCallable, k: int = 8):
        super().__init__(llm)
        self.k = k
        self.examples: list[dict[str, str]] = []
        # Learned label vocabulary (general; populated from ground-truth).
        self._labels: list[str] = []
        self._label_norm: dict[str, str] = {}
        # Derived subword index (rebuilt lazily when the example set changes).
        self._lock = threading.Lock()
        self._index_n = -1
        self._prefix = ""  # generically-detected shared boilerplate (vectors only)
        self._suffix = ""
        self._vocab: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._mat: np.ndarray | None = None

    # --- payload isolation (boilerplate detected generically, vectors only) --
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

    # --- character n-gram TF-IDF vector space --------------------------------
    def _ngrams(self, text: str) -> list[str]:
        s = re.sub(r"\s+", " ", self._payload(text).lower()).strip()
        grams: list[str] = []
        for n in range(CHAR_LO, CHAR_HI + 1):
            grams.extend(s[i : i + n] for i in range(len(s) - n + 1))
        return grams

    def _build_index(self) -> None:
        self._prefix, self._suffix = self._affixes()
        toks = [self._ngrams(e["input"]) for e in self.examples]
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
        for w, c in Counter(self._ngrams(text)).items():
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
        self._mat = None
        self._index_n = -1
        self._prefix = ""
        self._suffix = ""
        self._vocab = {}
        self._idf = {}
