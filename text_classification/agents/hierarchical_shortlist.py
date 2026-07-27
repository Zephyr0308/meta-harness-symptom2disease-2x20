"""Hierarchical-Shortlist Memory - coarse-to-fine two-stage retrieval.

Prior systems make a SINGLE retrieval pass and a SINGLE decision. On fine-grained
tasks the winning top-k nearest neighbours frequently contain several look-alike
categories, and the model must break the tie in one shot with evidence spread thin
across many competing categories. Offline analysis shows the true category sits
inside the nearest neighbourhood far more often than it ends up as the single top
pick, i.e. the shortlist is much more reliable than the commitment.

This system exploits that gap with a two-hop, coarse-to-fine mechanism:

  Stage 1 (COARSE): show the flat nearest cases (the proven frontier view) and ask
  the model for a RANKED shortlist of best candidate categories - not a final
  answer. The shortlist is grounded by intersecting it with the known label set and
  unioning in the strongest nearest-neighbour vote categories, so recall stays high
  even when the model omits or hallucinates a name.

  Stage 2 (FINE): retrieve fresh, CLASS-BALANCED evidence - the closest cases for
  each shortlisted category only - and present that small focused panel so the model
  makes its final decision with concentrated, side-by-side evidence for just the
  handful of categories still in contention.

Novel mechanism vs base: MULTI-HOP retrieval driven by model uncertainty (retrieve
-> shortlist -> re-retrieve focused -> commit) instead of one retrieval + one
answer. Not a parameter variant: predict() runs two dependent LLM calls whose second
retrieval is conditioned on the output of the first call.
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

STAGE1_TEMPLATE = """You are narrowing down a classification. Below are the most \
relevant solved cases retrieved from past experience, closest matches first.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Do NOT commit yet. Weigh the retrieved cases and list the categories that could \
plausibly be correct, most likely first.
- Give {m} candidates at most, each an exact category label copied from the cases.
- "final_answer" must be those candidate labels only, comma-separated, best first.

{{"reasoning": "[brief]", "final_answer": "[label1, label2, ...]"}}"""

STAGE2_TEMPLATE = """You are making a final decision between a short list of \
candidate categories. Below are the closest solved cases for EACH remaining \
candidate, so you can compare them side by side.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Only these candidates remain: {candidates}.
- Compare the problem against each candidate cases; focus on the details that \
separate the look-alike candidates.
- Choose exactly ONE of the listed candidates.
- "final_answer" must be that single category label, nothing else.

{{"reasoning": "[contrast the candidates, then justify]", "final_answer": "[one label]"}}"""

MAX_CHARS = 30000
TOKEN_RE = re.compile(r"[a-z0-9]+")


class HierarchicalShortlist(MemorySystem):
    """Two-stage coarse-to-fine retrieval: shortlist then focused discrimination."""

    def __init__(
        self,
        llm: LLMCallable,
        k: int = 8,
        shortlist: int = 4,
        per_class: int = 2,
        vote_pool: int = 12,
    ):
        super().__init__(llm)
        self.k = k                    # nearest cases shown in stage 1
        self.shortlist = shortlist    # max candidate categories carried to stage 2
        self.per_class = per_class    # focused cases per candidate in stage 2
        self.vote_pool = vote_pool    # neighbourhood used to ground the shortlist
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
        """Map a free-text candidate to the closest known canonical label."""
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

    def _format_flat(self, idxs: list[int]) -> str:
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

    def _format_panel(self, class_to_idxs: dict[str, list[int]]) -> str:
        """Focused, class-labelled panel for the (few) shortlisted candidates."""
        blocks, total = [], 0
        for lab, idxs in class_to_idxs.items():
            lines = [f"### Candidate: {lab}"]
            for i in idxs:
                ex = self.examples[i]
                question = ex.get("raw_question", ex["input"])
                lines.append(f"Q: {question}\nA: {lab}")
            block = "\n".join(lines)
            if total + len(block) > MAX_CHARS:
                break
            blocks.append(block)
            total += len(block) + 2
        return "\n\n".join(blocks)

    def _vote_classes(self, sims: np.ndarray) -> list[str]:
        order = np.argsort(-sims)[: self.vote_pool]
        score: dict[str, float] = defaultdict(float)
        for i in order:
            score[self.examples[int(i)]["target"]] += max(0.0, float(sims[int(i)]))
        return [c for c, _ in sorted(score.items(), key=lambda x: -x[1])]

    def _build_shortlist(self, raw: str, sims: np.ndarray) -> list[str]:
        proposed: list[str] = []
        for piece in raw.split(","):
            lab = self._match_label(piece)
            if lab and lab not in proposed:
                proposed.append(lab)
        for lab in self._vote_classes(sims):
            if lab not in proposed:
                proposed.append(lab)
            if len(proposed) >= self.shortlist:
                break
        return proposed[: self.shortlist]

    def _focused(self, shortlist: list[str], sims: np.ndarray) -> dict[str, list[int]]:
        by_class: dict[str, list[int]] = {}
        for lab in shortlist:
            cand = [i for i, e in enumerate(self.examples) if e["target"] == lab]
            cand.sort(key=lambda i: -float(sims[i]))
            if cand:
                by_class[lab] = cand[: self.per_class]
        return by_class

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        # Cold start: no memory -> single direct answer.
        if not self.examples:
            prompt = STAGE2_TEMPLATE.format(
                examples_section="", input=input, candidates="(use your knowledge)"
            )
            resp = self.call_llm(prompt)
            return extract_json_field(resp, "final_answer"), {"stage": "cold", "num_examples": 0}

        sims = self._sims(input)
        order = np.argsort(-sims)
        near = [int(i) for i in order[: self.k]]

        # Stage 1: coarse shortlist.
        s1_prompt = STAGE1_TEMPLATE.format(
            examples_section=self._format_flat(near), input=input, m=self.shortlist
        )
        s1_resp = self.call_llm(s1_prompt)
        s1_raw = extract_json_field(s1_resp, "final_answer")
        shortlist = self._build_shortlist(s1_raw, sims)

        # Degenerate shortlist -> fall back to stage-1 top pick / nearest vote.
        if len(shortlist) <= 1:
            answer = shortlist[0] if shortlist else self.examples[near[0]]["target"]
            return answer, {
                "stage": "stage1_only",
                "shortlist": shortlist,
                "num_examples": len(self.examples),
            }

        # Stage 2: fine, class-balanced discrimination among the shortlist only.
        focused = self._focused(shortlist, sims)
        s2_prompt = STAGE2_TEMPLATE.format(
            examples_section=self._format_panel(focused),
            input=input,
            candidates=", ".join(shortlist),
        )
        s2_resp = self.call_llm(s2_prompt)
        s2_raw = extract_json_field(s2_resp, "final_answer")
        final = self._match_label(s2_raw)
        if final not in shortlist:
            final = shortlist[0]
        return final, {
            "stage": "two_stage",
            "shortlist": shortlist,
            "num_examples": len(self.examples),
            "num_retrieved": len(near),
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
        return len(self._format_flat(list(range(min(self.k, len(self.examples))))))

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "k": self.k,
                "shortlist": self.shortlist,
                "per_class": self.per_class,
                "vote_pool": self.vote_pool,
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.k = data.get("k", self.k)
        self.shortlist = data.get("shortlist", self.shortlist)
        self.per_class = data.get("per_class", self.per_class)
        self.vote_pool = data.get("vote_pool", self.vote_pool)
        self._labels = []
        self._label_norm = {}
        for e in self.examples:
            lab = e["target"]
            if lab not in self._label_norm.values():
                self._labels.append(lab)
                self._label_norm[self._norm(lab)] = lab
        self._mat = None
        self._index_n = -1
