"""Pairwise-Runoff Commit - a focused binary re-decision on contested cases.

Builds on the retrieval-reliability-router frontier and keeps ALL of it byte-for-byte:
the TF-IDF k-NN selection, the reliability gate that drops demonstrations on the
low-signal tail, the standard demo prompt, and the snap/corroboration/hedge/fallback
commit layer. On the low-signal (no-demo) tail nothing changes.

Novel mechanism vs the frontier: a second-pass PAIRWISE RUNOFF on the reliable path.
The frontier makes ONE 22-way decision from a diluted k-neighbourhood in which several
look-alike classes compete; leave-one-out shows the true class is among the top-2
retrieved classes 0.85 of the time but the single best guess is right only 0.72 - a
real headroom that is only unlocked if the model can reliably pick between TWO focused
candidates instead of ranking all classes at once.

So when RETRIEVAL CONTESTS the model - the model committed to an on-manifold answer A,
yet some rival class R draws at least as much neighbourhood support (R is a serious
look-alike, not a singleton) - we hold a runoff:
  * gather the nearest exemplars of ONLY A and R (a few each) from the full memory,
  * re-ask the SAME commit prompt over just that focused, contrastive evidence set,
  * accept the model's choice only if it is A or R (never a third class).
Because the closest cases of both rivals are now side by side and undiluted, the model
makes the fine A-vs-R distinction on concentrated evidence rather than re-deriving it
from an 8-way mixture. The prompt is byte-identical to the winning one (only the
examples change), so this is not a prompt-architecture change - it is evidence
concentration. It fires only when retrieval genuinely disputes the model, so confident,
uncontested answers and the whole no-demo tail are untouched.

Why it is safe and general: the runoff can only ever return A (keep the model's answer)
or R (a class already corroborated by the neighbourhood), so it never sends the answer
off-manifold and never invents a class; on model-vs-retrieval disagreements the model
already beats blind plurality, so re-confirmation is the common, harmless outcome and
the rare flips go toward a retrieval-backed rival. Nothing dataset-specific is added:
labels, rivals and exemplars all come from ground-truth retrieval.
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

MAX_CHARS = 30000
TOKEN_RE = re.compile(r"[a-z0-9]+")


class PairwiseRunoffCommit(MemorySystem):
    """Router frontier + a focused binary runoff when retrieval contests the model."""

    def __init__(
        self,
        llm: LLMCallable,
        k: int = 8,
        flat_frac: float = 0.25,
        sim_floor: float = 0.62,
        runoff_per_class: int = 3,
        rival_min_support: int = 2,
    ):
        super().__init__(llm)
        self.k = k
        # Runoff settings (the new mechanism). runoff_per_class: how many nearest
        # exemplars of each of the two rival classes to show in the focused re-ask.
        # rival_min_support: a rival is "serious" only if at least this many of the k
        # neighbours carry its label (so we never run a runoff against a lone outlier).
        self.runoff_per_class = runoff_per_class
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

    def _class_neighbors(
        self, query: str, classes: list[str], per_class: int
    ) -> list[dict[str, str]]:
        """Nearest `per_class` exemplars of EACH given class, over the full memory,
        returned nearest-first overall (so 'closest matches first' still holds)."""
        self._ensure_index()
        sims = self._mat @ self._vectorize(query)
        order = np.argsort(-sims)
        want = {self._norm(c) for c in classes}
        seen: Counter = Counter()
        picked: list[tuple[dict[str, str], float]] = []
        for j in order:
            j = int(j)
            nlab = self._norm(self.examples[j]["target"])
            if nlab in want and seen[nlab] < per_class:
                picked.append((self.examples[j], float(sims[j])))
                seen[nlab] += 1
            if all(seen[w] >= per_class for w in want):
                break
        picked.sort(key=lambda p: -p[1])
        return [p[0] for p in picked]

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
        for n in neighbors:  # nearest-first, so ties keep the closest rival
            ln = self._norm(n["target"])
            if ln != a_norm and cnt[ln] > rival_sup:
                rival, rival_sup = n["target"], cnt[ln]
        return rival, rival_sup, a_sup

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        neighbors, sims = self._retrieve(input)
        runoff_info: dict[str, Any] | None = None
        if self._is_reliable(neighbors, sims):
            # Reliable neighbourhood -> frontier path (demos + corroboration commit).
            prompt = PROMPT_TEMPLATE.format(
                examples_section=self._format(neighbors), input=input
            )
            response = self.call_llm(prompt)
            raw = extract_json_field(response, "final_answer")
            final, mode = self._resolve(raw, neighbors)
            route = "demos"
            # --- Pairwise runoff (the new mechanism) ---------------------------
            # Only when the model gave a confident, on-manifold answer ("model")
            # that retrieval CONTESTS: a serious rival R draws >= support. Re-ask
            # the SAME commit prompt over only the nearest exemplars of A and R.
            if mode == "model":
                rival, rival_sup, a_sup = self._find_rival(final, neighbors)
                if (
                    rival is not None
                    and rival_sup >= self.rival_min_support
                    and rival_sup >= a_sup
                ):
                    focused = self._class_neighbors(
                        input, [final, rival], self.runoff_per_class
                    )
                    r_prompt = PROMPT_TEMPLATE.format(
                        examples_section=self._format(focused), input=input
                    )
                    r_resp = self.call_llm(r_prompt)
                    r_raw = extract_json_field(r_resp, "final_answer")
                    r_lab, _ = self._snap(r_raw)
                    allowed = {self._norm(final), self._norm(rival)}
                    # Accept only A or R; anything else -> keep the original answer.
                    chosen = final
                    if r_lab is not None and self._norm(r_lab) in allowed:
                        chosen = r_lab
                    runoff_info = {
                        "answer_A": final,
                        "rival_R": rival,
                        "rival_support": rival_sup,
                        "answer_support": a_sup,
                        "runoff_raw": r_raw,
                        "chosen": chosen,
                    }
                    if self._norm(chosen) != self._norm(final):
                        mode = "runoff-flip"
                    else:
                        mode = "runoff-keep"
                    final = chosen
                    response = r_resp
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
            "runoff": runoff_info,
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
