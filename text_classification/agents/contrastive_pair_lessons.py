"""Contrastive-Pair Lessons - learn-time LLM-distilled discriminators for confusable pairs.

Builds on the retrieval-reliability-router frontier and keeps ALL of its prediction
machinery: the TF-IDF k-NN selection, the reliability gate that drops demonstrations on
the low-signal tail, and the full snap/corroboration/hedge/fallback commit layer. The
no-demo tail is untouched.

Novel mechanism vs the frontier: a new LEARNING STRATEGY. Instead of only storing raw
examples, this system distils, once at learn time, a small library of CONTRASTIVE
LESSONS for the class pairs the store itself confuses. It (1) mines empirically
confusable pairs by leave-one-out over the store - pairs of classes that repeatedly
CO-DOMINATE a case's own k-NN neighbourhood (a data-driven proxy for "these look
alike"); then (2) for each top pair {X, Y}, makes ONE grounded LLM call that reads a
few confirmed cases of X and of Y and writes a 1-2 line rule for telling them apart
BASED ONLY ON THOSE CASES (so it captures the store's local convention, not a generic
textbook prior).

At predict time, on the reliable path only, it looks at the two dominant classes in the
retrieved neighbourhood; if that pair has a distilled lesson, the lesson is injected
into the prompt as a short "Key distinction" note before the model decides. Everything
else - demonstrations, decision, and the entire commit layer - is unchanged, so the
model still makes the call and the answer can never leave the label manifold.

This differs from earlier attempts: it does not replace demonstrations with abstract
signatures (contrastive_field_guide) and does not inject a neighbour-label tally
(consensus priming). It keeps the raw demonstrations and ADDS a targeted, exemplar-
grounded discriminator only for the specific look-alike pair that is actually live.

Why it is principled and general: confusable pairs are discovered from the data (no
dataset hardcoding), the lessons are authored by the LLM from the store's own confirmed
cases, and injection is triggered purely by which classes recur in the neighbourhood.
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
{lessons_section}
**Problem:**
{input}

**Instructions:**
- Compare the problem to the retrieved cases and follow the pattern of the closest matches.
- Think briefly, then commit to one answer.
- "final_answer" must be a concise answer only (no explanation, no extra words).

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""

# Learn-time prompt that distils a contrastive discriminator from real confirmed cases.
LESSON_TEMPLATE = """You are writing a concise reference note comparing two easily-confused
categories, using CONFIRMED past cases. Using ONLY the confirmed cases below, write ONE short
rule (max 2 sentences) for telling them apart: name the features that appear in "{x}" cases
but not "{y}" cases, and vice-versa. Do not use outside knowledge; describe only what these
cases show.

Confirmed "{x}" cases:
{x_cases}

Confirmed "{y}" cases:
{y_cases}

Respond in JSON:
{{"reasoning": "[brief]", "final_answer": "[one rule, <=2 sentences, mentioning both {x} and {y}]"}}"""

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


class ContrastivePairLessons(MemorySystem):
    """Router frontier + a learn-time library of LLM-distilled contrastive-pair lessons."""

    def __init__(
        self,
        llm: LLMCallable,
        k: int = 8,
        flat_frac: float = 0.25,
        sim_floor: float = 0.62,
        max_pairs: int = 8,
        min_cooc: int = 3,
        cases_per_class: int = 5,
        pair_support: int = 2,
    ):
        super().__init__(llm)
        self.k = k
        # Reliability gate thresholds. flat_frac: a neighbourhood is "flat" (no
        # consensus) if the most common label covers <= this fraction of the k
        # neighbours (0.25 == "no class appears more than twice out of eight").
        # sim_floor: the top cosine similarity is a "weak match" below this value.
        # Demos are dropped only when BOTH hold. Robust across sim_floor in a wide
        # band; the conjunction restricts firing to the genuine low-signal tail.
        self.flat_frac = flat_frac
        self.sim_floor = sim_floor
        # Contrastive-lesson settings (the new mechanism).
        # max_pairs: cap on the number of distilled lessons (bounds learn-time calls).
        # min_cooc: a pair must co-dominate this many neighbourhoods (LOO) to qualify.
        # cases_per_class: exemplars per class shown to the lesson distiller.
        # pair_support: at predict time each of the two live classes must have this
        #   much neighbourhood support before a lesson is injected.
        self.max_pairs = max_pairs
        self.min_cooc = min_cooc
        self.cases_per_class = cases_per_class
        self.pair_support = pair_support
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
        # Distilled contrastive lessons, keyed by frozenset({norm_x, norm_y}).
        self._lessons: dict[frozenset, str] = {}
        self._lessons_built_n = -1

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

    # --- learn-time contrastive-lesson library (the new mechanism) -----------
    def _mine_confusable_pairs(self) -> list[tuple[str, str]]:
        """Leave-one-out over the store: pairs of classes that repeatedly CO-DOMINATE a
        case's own k-NN neighbourhood are treated as look-alikes (data-driven, general).
        Assumes the TF-IDF index is already built (caller ensures it outside the lock)."""
        if self._mat is None:
            return []
        cooc: Counter = Counter()
        n = len(self.examples)
        for i in range(n):
            sims = self._mat @ self._mat[i]
            sims[i] = -1.0  # exclude self
            order = np.argsort(-sims)[: self.k]
            labs = [self._norm(self.examples[int(j)]["target"]) for j in order]
            top = Counter(labs).most_common(2)
            if len(top) >= 2 and top[0][1] >= 2 and top[1][1] >= 2:
                cooc[tuple(sorted([top[0][0], top[1][0]]))] += 1
        pairs = [p for p, c in cooc.most_common() if c >= self.min_cooc]
        return pairs[: self.max_pairs]

    def _class_examples(self, norm_label: str, limit: int) -> list[str]:
        out = []
        for e in self.examples:
            if self._norm(e["target"]) == norm_label:
                out.append(e.get("raw_question", e["input"]))
                if len(out) >= limit:
                    break
        return out

    def _build_lessons(self) -> None:
        """Distil one contrastive lesson per mined pair via a single grounded LLM call.
        Done once, entirely under the lock, so concurrent first-predict workers all see
        a complete lesson library (the distillation cost is a one-time <= max_pairs calls)."""
        self._ensure_index()  # build TF-IDF index OUTSIDE the lock (it locks internally)
        with self._lock:
            if self._lessons_built_n == len(self.examples):
                return
            lessons: dict[frozenset, str] = {}
            for nx, ny in self._mine_confusable_pairs():
                x_lab = self._label_norm.get(nx, nx)
                y_lab = self._label_norm.get(ny, ny)
                x_cases = self._class_examples(nx, self.cases_per_class)
                y_cases = self._class_examples(ny, self.cases_per_class)
                if not x_cases or not y_cases:
                    continue
                prompt = LESSON_TEMPLATE.format(
                    x=x_lab,
                    y=y_lab,
                    x_cases="\n".join(f"- {c}" for c in x_cases),
                    y_cases="\n".join(f"- {c}" for c in y_cases),
                )
                try:
                    rule = extract_json_field(
                        self.call_llm(prompt), "final_answer"
                    ).strip()
                except Exception:
                    rule = ""
                if rule:
                    lessons[frozenset((nx, ny))] = rule
            self._lessons = lessons
            self._lessons_built_n = len(self.examples)

    def _lesson_for(self, neighbors: list[dict[str, str]]) -> str:
        """Return the injectable lesson section for the neighbourhood's two dominant
        classes, if a distilled lesson exists and both have real support. Else ''."""
        if not self._lessons or not neighbors:
            return ""
        cnt = Counter(self._norm(n["target"]) for n in neighbors)
        top = cnt.most_common(2)
        if len(top) < 2:
            return ""
        (a, na), (b, nb) = top[0], top[1]
        if na < self.pair_support or nb < self.pair_support:
            return ""
        rule = self._lessons.get(frozenset((a, b)))
        if not rule:
            return ""
        return f"\n**Key distinction between look-alike categories:**\n- {rule}\n"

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
    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        # Distil the contrastive-lesson library once, on the first prediction (the store
        # is complete by then in offline mode). Cheap: <= max_pairs LLM calls total.
        if self._lessons_built_n != len(self.examples) and self.examples:
            self._build_lessons()
        neighbors, sims = self._retrieve(input)
        lesson = ""
        if self._is_reliable(neighbors, sims):
            # Reliable neighbourhood -> frontier path (demos + corroboration commit),
            # with a distilled "Key distinction" note injected iff the two dominant
            # classes are a known confusable pair.
            lesson = self._lesson_for(neighbors)
            prompt = PROMPT_TEMPLATE.format(
                examples_section=self._format(neighbors),
                lessons_section=lesson,
                input=input,
            )
            response = self.call_llm(prompt)
            raw = extract_json_field(response, "final_answer")
            final, mode = self._resolve(raw, neighbors)
            route = "demos"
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
            "lesson_injected": bool(lesson),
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
        self._lessons = {}
        self._lessons_built_n = -1
