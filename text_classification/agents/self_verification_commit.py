"""Self-Verification Commit - a Chain-of-Verification self-check on contested cases.

Builds on the retrieval-reliability-router frontier and keeps ALL of it byte-for-byte:
the TF-IDF k-NN selection, the reliability gate that drops demonstrations on the
low-signal tail, the standard demo prompt, and the snap/corroboration/hedge/fallback
commit layer. On the low-signal (no-demo) tail nothing changes.

Novel mechanism vs the frontier: a second-pass INTROSPECTIVE VERIFICATION (a
Chain-of-Verification / self-refine step) on the reliable path. The frontier commits
the model's first answer once; but on look-alike cases the first pass can anchor on a
plausible-but-wrong class. Rather than pre-selecting a rival from retrieval geometry
(the model already beats retrieval statistics), we let the MODEL audit itself: when
retrieval CONTESTS the committed answer A - a rival class draws at least as much
neighbourhood support - we re-ask the model to verify A against the problem:
  * state the hallmark features it would expect if A were correct,
  * check them against the actual problem,
  * keep A if it fits, else name the option that matches better.

This differs fundamentally from evidence-concentration approaches: the alternative is
proposed by the model's own reasoning, not chosen by retrieval, so the model can
correct toward a class the neighbourhood under-represents. To keep this from
hallucinating flips (the failure mode of unconstrained self-revision), a proposed
correction B is accepted ONLY if it is corroborated by the retrieved neighbourhood (B
appears among the k nearest cases); otherwise the original answer A stands. So the
verifier can veto A in favour of a retrieval-supported alternative but can never send
the answer to an unsupported class.

Fully general: the trigger, the corroboration guard and the label set all come from
ground-truth retrieval; nothing dataset-specific is added.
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

# Demonstration-free prompt used when retrieval is deemed unreliable. Kept
# byte-identical to the standard no-memory baseline so the model reasons purely from
# the task description (which already carries the option set) and its own knowledge.
NO_DEMO_TEMPLATE = """Answer the following question.

{input}

**Answer in this exact JSON format:**
{{
  "reasoning": "[Your chain of thought / reasoning process]",
  "final_answer": "[Your concise final answer here]"
}}
"""

# Self-verification prompt. Re-uses the same JSON discipline as the commit prompt but
# asks the model to audit a specific candidate answer against the problem.
VERIFY_TEMPLATE = """You are double-checking a proposed answer to the problem below.

**Problem:**
{input}

**Proposed answer:** {answer}

**Instructions:**
- State the hallmark features you would expect if "{answer}" were the correct answer.
- Check them against the problem. Decide whether the problem CLEARLY fits "{answer}".
- If it clearly does NOT fit and another option matches the problem better, give that \
corrected option. Otherwise keep "{answer}".
- "final_answer" must be a single option only (no explanation, no extra words).

{{"reasoning": "[your checks]", "fits": "[yes/no]", "final_answer": "[your answer]"}}"""

MAX_CHARS = 30000
TOKEN_RE = re.compile(r"[a-z0-9]+")


class SelfVerificationCommit(MemorySystem):
    """Router frontier + a self-verification pass when retrieval contests the model."""

    def __init__(
        self,
        llm: LLMCallable,
        k: int = 8,
        flat_frac: float = 0.25,
        sim_floor: float = 0.62,
        rival_min_support: int = 2,
    ):
        super().__init__(llm)
        self.k = k
        # A self-verification pass is triggered only when a rival class draws at least
        # this many of the k neighbours (so the model self-audits only when retrieval
        # genuinely disputes its answer, not on lone-outlier neighbourhoods).
        self.rival_min_support = rival_min_support
        # Reliability gate thresholds. flat_frac: a neighbourhood is "flat" (no
        # consensus) if the most common label covers <= this fraction of the k
        # neighbours (0.25 == "no class appears more than twice out of eight").
        # sim_floor: the top cosine similarity is a "weak match" below this value.
        # Demos are dropped only when BOTH hold. Robust across sim_floor in a wide
        # band; the conjunction restricts firing to the genuine low-signal tail.
        self.flat_frac = flat_frac
        self.sim_floor = sim_floor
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

    def _retrieve(self, query: str) -> tuple[list[dict[str, str]], list[float]]:
        if not self.examples:
            return [], []
        self._ensure_index()
        sims = self._mat @ self._vectorize(query)
        order = np.argsort(-sims)[: self.k]
        return [self.examples[int(i)] for i in order], [float(sims[int(i)]) for i in order]

    def _is_reliable(
        self, neighbors: list[dict[str, str]], sims: list[float]
    ) -> bool:
        """Retrieval is reliable unless the neighbourhood is BOTH flat (no consensus)
        AND weakly matched (low top similarity). In that tail the demos mislead."""
        if not neighbors:
            return False
        labels = [n["target"] for n in neighbors]
        top_frac = max(Counter(labels).values()) / len(labels)
        flat = top_frac <= self.flat_frac
        weak = (sims[0] if sims else 0.0) < self.sim_floor
        return not (flat and weak)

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
        """Commit to a single label. Returns (final_label, mode)."""
        labels = [n["target"] for n in neighbors]
        lab, subs = self._snap(raw_answer)
        if lab is not None:
            # Corroboration gate (the new mechanism): a confident single-label
            # answer is committed only if the retrieved neighbourhood supports it.
            # A label with zero neighbourhood support is "off-manifold" - the model
            # chose a class none of its own nearest precedents back - so defer to
            # the nearest precedent instead. Corroborated answers (incl. minority
            # ones) are always kept: the model beats blind majority voting.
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

    def _resolve_no_demo(self, raw_answer: str, neighbors: list[dict[str, str]]) -> str:
        """Commit an answer produced WITHOUT demonstrations. Snap it onto the learned
        label set; do NOT corroborate/override with the (untrusted) neighbours. Only
        an unusable generation falls back to the nearest precedent as a last resort."""
        lab, subs = self._snap(raw_answer)
        if lab is not None:
            return lab
        if subs:
            return subs[0]
        if neighbors:  # unusable generation: nearest precedent is the safest guess
            return neighbors[0]["target"]
        return raw_answer.strip()

    # --- MemorySystem API ----------------------------------------------------
    def _find_rival(
        self, answer: str, neighbors: list[dict[str, str]]
    ) -> tuple[str | None, int, int]:
        """Return (rival_label, rival_support, answer_support). The rival is the
        neighbourhood class with the most support OTHER than the model's answer."""
        cnt: Counter = Counter(self._norm(n["target"]) for n in neighbors)
        a_norm = self._norm(answer)
        a_sup = cnt.get(a_norm, 0)
        rival = None
        rival_sup = 0
        for n in neighbors:
            ln = self._norm(n["target"])
            if ln != a_norm and cnt[ln] > rival_sup:
                rival, rival_sup = n["target"], cnt[ln]
        return rival, rival_sup, a_sup

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        neighbors, sims = self._retrieve(input)
        verify_info: dict[str, Any] | None = None
        if self._is_reliable(neighbors, sims):
            # Reliable neighbourhood -> frontier path (demos + corroboration commit).
            prompt = PROMPT_TEMPLATE.format(
                examples_section=self._format(neighbors), input=input
            )
            response = self.call_llm(prompt)
            raw = extract_json_field(response, "final_answer")
            final, mode = self._resolve(raw, neighbors)
            route = "demos"
            # --- Self-verification (the new mechanism) -------------------------
            # When the model gave a confident, on-manifold answer ("model") that
            # retrieval CONTESTS (a serious rival draws >= support), ask the model
            # to audit its own answer. Accept a proposed correction only if it is
            # corroborated by the neighbourhood (guards against hallucinated flips).
            if mode == "model":
                rival, rival_sup, a_sup = self._find_rival(final, neighbors)
                if (
                    rival is not None
                    and rival_sup >= self.rival_min_support
                    and rival_sup >= a_sup
                ):
                    v_prompt = VERIFY_TEMPLATE.format(input=input, answer=final)
                    v_resp = self.call_llm(v_prompt)
                    v_raw = extract_json_field(v_resp, "final_answer")
                    v_lab, _ = self._snap(v_raw)
                    labels_norm = {self._norm(n["target"]) for n in neighbors}
                    chosen = final
                    # Accept a correction only if it differs from A AND is on-manifold.
                    if (
                        v_lab is not None
                        and self._norm(v_lab) != self._norm(final)
                        and self._norm(v_lab) in labels_norm
                    ):
                        chosen = v_lab
                    verify_info = {
                        "answer_A": final,
                        "rival_R": rival,
                        "rival_support": rival_sup,
                        "answer_support": a_sup,
                        "verify_raw": v_raw,
                        "chosen": chosen,
                    }
                    mode = (
                        "verify-flip"
                        if self._norm(chosen) != self._norm(final)
                        else "verify-keep"
                    )
                    final = chosen
                    response = v_resp
        else:
            # Unreliable neighbourhood -> drop demos, reason from knowledge, snap only.
            prompt = NO_DEMO_TEMPLATE.format(input=input)
            response = self.call_llm(prompt)
            raw = extract_json_field(response, "final_answer")
            final = self._resolve_no_demo(raw, neighbors)
            mode = "no-demo"
            route = "no_demos"
        return final, {
            "full_response": response,
            "raw_answer": raw,
            "resolution": mode,
            "route": route,
            "verify": verify_info,
            "top_sim": round(sims[0], 4) if sims else None,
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
