"""Dense-Symptom Retrieval - strip shared task boilerplate so both the retrieval
vectors and the demonstrations carry only the DISCRIMINATIVE payload of each case.

In this task family every input is wrapped in an identical instruction template
(task description, the full label list, formatting rules) around a short unique
payload. Empirically that shared wrapper is ~80% of every stored example, so the
frontier's k demonstrations repeat the same long boilerplate k times, and its
TF-IDF similarity is measured largely over tokens that are constant across the
whole corpus - diluting the payload signal that actually separates classes.

Novel mechanism vs base (memory REPRESENTATION, not selection or compression):
at learn time we detect the boilerplate GENERICALLY as the longest common prefix
and suffix shared by the stored inputs, and strip it. The remaining payload is
kept verbatim (no summarisation, no centroids) and used for BOTH:
  * the TF-IDF space  -> neighbour scoring is no longer diluted by the constant
    wrapper, so cases are ranked on payload overlap alone;
  * the demonstrations -> each shown case is the dense "payload -> label" pair,
    still flat and nearest-first, focusing the model's attention on the signal
    instead of re-reading the instructions k times.
The query is still shown in full (it needs the task instructions). Common-affix
detection is dataset-agnostic and degrades to a no-op when inputs share no wrapper.
A retrieval-grounded commitment layer (inherited) turns unusable generations into
a committed label. Nothing about any dataset is hardcoded.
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
MIN_AFFIX = 16  # only treat a shared prefix/suffix as boilerplate above this length


class DenseSymptomRetrieval(MemorySystem):
    """Boilerplate-stripped dense k-NN few-shot + answer-commitment layer."""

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
        # Auto-detected shared boilerplate (longest common prefix / suffix).
        self._pre = ""
        self._suf = ""

    # --- generic boilerplate detection --------------------------------------
    @staticmethod
    def _lcp(strs: list[str]) -> str:
        if not strs:
            return ""
        lo, hi = min(strs), max(strs)  # common prefix bounded by lexical extremes
        i = 0
        while i < len(lo) and i < len(hi) and lo[i] == hi[i]:
            i += 1
        return lo[:i]

    def _detect_affixes(self, texts: list[str]) -> None:
        if len(texts) < 2:
            self._pre, self._suf = "", ""
            return
        pre = self._lcp(texts)
        suf = self._lcp([t[::-1] for t in texts])[::-1]
        self._pre = pre if len(pre) >= MIN_AFFIX else ""
        self._suf = suf if len(suf) >= MIN_AFFIX else ""

    def _strip(self, text: str) -> str:
        body = text
        if self._pre and body.startswith(self._pre):
            body = body[len(self._pre):]
        if self._suf and body.endswith(self._suf):
            body = body[: len(body) - len(self._suf)]
        body = body.strip()
        return body if body else text.strip()  # never collapse to empty

    # --- TF-IDF vector space (built over stripped payloads) ------------------
    def _tok(self, text: str) -> list[str]:
        return TOKEN_RE.findall(text.lower())

    def _build_index(self) -> None:
        raw = [e["input"] for e in self.examples]
        self._detect_affixes(raw)
        texts = [self._strip(t) for t in raw]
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
        # Vectorise the query in the SAME stripped space as the stored payloads.
        sims = self._mat @ self._vectorize(self._strip(query))
        order = np.argsort(-sims)[: self.k]
        return [self.examples[int(i)] for i in order]

    def _format(self, neighbors: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in neighbors:
            # Dense payload -> label pair (boilerplate stripped), nearest-first.
            question = self._strip(ex["input"])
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
        self._ensure_index()  # ensure affixes are detected before stripping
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
        self._pre = ""
        self._suf = ""
        self._mat = None
        self._index_n = -1
