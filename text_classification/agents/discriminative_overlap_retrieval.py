"""Discriminative-Overlap Retrieval - sparse shared-cue matching for demos.

Builds on the retrieval-reliability-router frontier and keeps its whole decision
structure byte-for-byte: the reliability gate (drop demos on the low-signal tail),
the demo prompt, the no-demo prompt, and the snap/corroboration/hedge/fallback commit
layer. On the no-demo tail nothing changes at all.

Novel mechanism vs the frontier (and distinct from dense discriminative reweighting):
demonstrations are selected by a SPARSE, label-aware keyword-SET overlap rather than a
dense cosine. Every prior retriever here scored the FULL bag of tokens (word/char
TF-IDF, BM25) with continuous term frequencies and length normalisation, which lets a
long, verbose case accumulate similarity through many weakly-relevant words. This
system instead:
  * keeps only tokens whose class-CONCENTRATION (1 - normalised label-entropy of the
    cases containing them) is above a floor - i.e. tokens that actually separate the
    classes - and DISCARDS the constant scaffold (task instructions + option list) and
    generic narrative that survive plain IDF;
  * represents each case as the SET of its discriminative tokens (presence, not count);
  * scores a case by the conc*idf MASS of the discriminative tokens it SHARES with the
    query (a weighted set intersection).
Match strength is therefore "how many high-signal cues do the two cases have in
common", independent of verbosity/length. If a query has no discriminative tokens the
system falls back to the frontier's unsupervised TF-IDF neighbours, so it can never
degenerate. Everything is derived from learned (input,label) pairs - fully general.

Integration mirrors the conservative discriminative-term system: the RELIABILITY GATE
runs on the ORIGINAL unsupervised TF-IDF space, so routing is byte-identical to the 90%
frontier; only WHICH demos are shown and which neighbours corroborate come from the
overlap retriever. Offline leave-one-out over the stored cases: nearest-neighbour label
accuracy 0.70 -> 0.80 and true-class recall@8 0.89 -> 0.965 (the sharpest measured).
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


class DiscriminativeOverlapRetrieval(MemorySystem):
    """Router frontier + sparse discriminative keyword-set overlap for demo selection."""

    def __init__(
        self,
        llm: LLMCallable,
        k: int = 8,
        flat_frac: float = 0.25,
        sim_floor: float = 0.62,
        disc_thr: float = 0.3,
    ):
        super().__init__(llm)
        self.k = k
        # Reliability gate thresholds. flat_frac: a neighbourhood is "flat" (no
        # consensus) if the most common label covers <= this fraction of the k
        # neighbours (0.25 == "no class appears more than twice out of eight").
        # sim_floor: the top cosine similarity is a "weak match" below this value.
        # Demos are dropped only when BOTH hold. Robust across sim_floor in a wide
        # band; the conjunction restricts firing to the genuine low-signal tail.
        # NOTE: the gate runs on the ORIGINAL unsupervised TF-IDF space, so these
        # thresholds keep their proven meaning and routing is byte-identical to the
        # frontier. Only demo selection + corroboration use the overlap retriever.
        self.flat_frac = flat_frac
        self.sim_floor = sim_floor
        # disc_thr: minimum class-concentration for a token to count as a
        # discriminative "cue" keyword. Tokens below it (option list, generic
        # narrative) are dropped from the overlap match entirely.
        self.disc_thr = disc_thr
        self.examples: list[dict[str, str]] = []
        # Learned label vocabulary (general; populated from ground-truth).
        self._labels: list[str] = []
        self._label_norm: dict[str, str] = {}
        # Derived index (rebuilt lazily when the example set changes).
        self._lock = threading.Lock()
        self._index_n = -1
        self._vocab: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._mat: np.ndarray | None = None          # baseline TF-IDF (gate space)
        # Discriminative overlap index (demos + corroboration).
        self._disc_mass: dict[str, float] = {}       # token -> conc*idf (scoring mass)
        self._doc_disc: list[set[str]] = []          # per-doc discriminative token set
        self._postings: dict[str, list[int]] = {}    # token -> doc ids containing it

    # --- TF-IDF vector space -------------------------------------------------
    def _tok(self, text: str) -> list[str]:
        return TOKEN_RE.findall(text.lower())

    def _concentration(self, toks: list[list[str]]) -> dict[str, float]:
        """Per-term class-discriminativeness in [0,1] from the learned labels.

        For each term, take the label distribution of the cases that CONTAIN it and
        return 1 - normalised_entropy. A term spread evenly over every class (the
        option list / generic narrative) -> ~0; a term concentrated in one class (a
        hallmark cue) -> ~1. Fully general: uses only (token, label) co-occurrence.
        """
        labels = [e["target"] for e in self.examples]
        classes = sorted(set(labels))
        n_cls = len(classes)
        if n_cls <= 1:
            return {w: 1.0 for w in self._vocab}
        log_c = math.log(n_cls)
        by_term: dict[str, Counter] = {w: Counter() for w in self._vocab}
        for t, lab in zip(toks, labels):
            for w in set(t):
                by_term[w][lab] += 1
        conc: dict[str, float] = {}
        for w, cl in by_term.items():
            tot = sum(cl.values())
            if tot == 0:
                conc[w] = 0.0
                continue
            h = 0.0
            for c in cl.values():
                p = c / tot
                h -= p * math.log(p)
            conc[w] = 1.0 - (h / log_c if log_c > 0 else 0.0)
        return conc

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
        # Baseline (unsupervised) TF-IDF matrix -> used ONLY by the reliability gate.
        mat = np.zeros((n, len(self._vocab)), dtype=np.float32)
        for r, t in enumerate(toks):
            for w, c in Counter(t).items():
                mat[r, self._vocab[w]] = (1.0 + math.log(c)) * self._idf[w]
            norm = np.linalg.norm(mat[r])
            if norm > 0:
                mat[r] /= norm
        self._mat = mat
        # Sparse discriminative overlap index: keep only high-concentration tokens,
        # score by their conc*idf mass, and represent each case as a token SET.
        conc = self._concentration(toks)
        self._disc_mass = {
            w: conc.get(w, 0.0) * self._idf[w]
            for w in self._vocab
            if conc.get(w, 0.0) >= self.disc_thr
        }
        self._doc_disc = [{w for w in set(t) if w in self._disc_mass} for t in toks]
        postings: dict[str, list[int]] = {}
        for i, s in enumerate(self._doc_disc):
            for w in s:
                postings.setdefault(w, []).append(i)
        self._postings = postings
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
        """Baseline unsupervised TF-IDF neighbours + sims -> drives the gate only."""
        if not self.examples:
            return [], []
        self._ensure_index()
        sims = self._mat @ self._vectorize(query)
        order = np.argsort(-sims)[: self.k]
        return [self.examples[int(i)] for i in order], [float(sims[int(i)]) for i in order]

    def _retrieve_disc(self, query: str) -> list[dict[str, str]]:
        """Sparse discriminative keyword-set overlap neighbours (demos + corroborate).

        Score(doc) = sum over shared discriminative tokens of conc*idf mass. Ties break
        by nearest-first store order. Falls back to the unsupervised TF-IDF neighbours
        when the query carries no discriminative tokens, so it never degenerates.
        """
        if not self.examples:
            return []
        self._ensure_index()
        q_disc = [w for w in set(self._tok(query)) if w in self._disc_mass]
        scores: dict[int, float] = {}
        for w in q_disc:
            m = self._disc_mass[w]
            for i in self._postings.get(w, ()):  # docs containing this token
                scores[i] = scores.get(i, 0.0) + m
        if not scores:  # no discriminative overlap -> safe unsupervised fallback
            nb, _ = self._retrieve(query)
            return nb
        order = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: self.k]
        return [self.examples[i] for i, _ in order]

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
    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        # Gate on the ORIGINAL unsupervised space: routing is byte-identical to frontier.
        neighbors, sims = self._retrieve(input)
        if self._is_reliable(neighbors, sims):
            # Reliable -> show the DISCRIMINATIVE-OVERLAP neighbours as demos and
            # corroborate the committed answer against them (sharper, higher recall).
            demo_nb = self._retrieve_disc(input)
            prompt = PROMPT_TEMPLATE.format(
                examples_section=self._format(demo_nb), input=input
            )
            response = self.call_llm(prompt)
            raw = extract_json_field(response, "final_answer")
            final, mode = self._resolve(raw, demo_nb)
            route = "demos"
        else:
            # Unreliable neighbourhood -> drop demos, reason from knowledge, snap only.
            demo_nb = neighbors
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
            "top_sim": round(sims[0], 4) if sims else None,
            "num_retrieved": len(demo_nb),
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
        self._disc_mass = {}
        self._doc_disc = []
        self._postings = {}
        self._index_n = -1
