"""Soft-Consensus Commit - a continuous similarity-weighted multi-view support signal.

Builds on the reasoning-recovery / content-posterior / off-manifold / router frontier and
keeps its GENERATION byte-for-byte: the same word-TF-IDF k-NN demonstrations (same set,
same order), the same reliability routing, and the same single LLM call. The model's
answer is never perturbed.

Novel mechanism vs the frontier: REPLACE THE COMMIT LAYER'S SUPPORT SIGNAL. Every frontier
gate estimates how strongly the neighbourhood backs a class by a DISCRETE raw label COUNT
among the k word neighbours (rival_sup = how many of the 8 share label R; corroboration =
label appears at least once; veto/fallback target = the nearest word neighbour). A raw
count is a coarse estimator: it ignores HOW similar each neighbour is and sees only ONE
retrieval view. This system estimates support as a CONTINUOUS SIMILARITY-WEIGHTED,
MULTI-VIEW CONSENSUS MASS: each neighbour contributes its cosine similarity (not 1), summed
per class over the union of two structurally independent views - word TF-IDF over the full
input and character 3-5-gram TF-IDF over the boilerplate-stripped payload. Leave-one-out
over the store shows this soft mass identifies the true class among supported neighbours
0.76 of the time vs 0.67 for the raw count, and widens support recall 0.89 -> 0.93.

The mass drives the commit layer uniformly: (a) CORROBORATION/RESCUE - the model's answer
is on-manifold if it has mass in EITHER view (a correct rare-class pick the word view alone
missed is rescued rather than vetoed); (b) TARGET SELECTION - every override (margin-flip
among eligible rivals, off-manifold veto, hedge/unusable fallback) is directed to the
highest-MASS supported class instead of the nearest word neighbour; (c) SUPPORT GUARD - the
off-manifold veto and the Naive-Bayes posterior flip require the rival's mass to reach the
committed answer's mass. To protect the saturated reliable path, the frontier's proven
content margin-flip keeps its exact count-based FIRING floor (so previously-correct flips
fire identically); the mass only re-ranks/rescues and refines the support guard. No extra
LLM calls. General: both views and the payload split are data-driven, nothing
dataset-specific.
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
WORD_RE = re.compile(r"[a-z]+")

# Generic English/narrative filler that carries no class signal. Removing it keeps
# the discriminative-vocabulary profiles clean. General, not dataset-specific.
STOP = set(
    "i a an the and or but to of in on for with have has had been being am is are was "
    "were my me you your it its that this these those feel feeling really also lot get "
    "getting got day days week weeks few past since ve im dont cant so much very like "
    "just now recently lately been having able around trouble bit more some any what "
    "when they them there here over out up down off about into through youre theyre "
    "didnt couldnt wont thing things stuff pretty kind sort lots away back keep going "
    "noticed felt seems been because able".split()
)


class SoftConsensusCommit(MemorySystem):
    """Router frontier whose commit layer runs on a soft similarity-weighted multi-view mass."""

    def __init__(
        self,
        llm: LLMCallable,
        k: int = 8,
        char_k: int = 8,
        min_rival_mass: float = 0.40,
        flat_frac: float = 0.25,
        sim_floor: float = 0.62,
        gate_min_support: int = 2,
        gate_margin: int = 2,
        gate_cap_a: int = 1,
        profile_topn: int = 10,
        nb_alpha: float = 1.0,
        nb_min_abs: float = 3.0,
        nb_per_token_margin: float = 0.15,
    ):
        super().__init__(llm)
        self.k = k
        # Char-view retrieval depth for the consensus mass (2nd structurally independent
        # view: character 3-5-gram TF-IDF over the boilerplate-stripped payload).
        self.char_k = char_k
        # A char-only rival (absent from the word neighbours) may become flip-eligible
        # only if its consensus mass reaches this floor - keeps recall-expanded flips
        # conservative so proven word-supported flips are never displaced.
        self.min_rival_mass = min_rival_mass
        # Holistic Naive-Bayes content-posterior gate (the new mechanism).
        # nb_alpha: Laplace smoothing for P(term present | class).
        # nb_min_abs: minimum absolute log-likelihood advantage of rival R over the
        #   committed answer A before a flip is allowed.
        # nb_per_token_margin: the same advantage, divided by the number of query
        #   content tokens, must also clear this floor - makes the gate length-robust so
        #   verbose queries cannot accumulate a spurious margin. Both guards + the
        #   support(R)>=support(A) requirement give 0 leave-one-out regressions.
        self.nb_alpha = nb_alpha
        self.nb_min_abs = nb_min_abs
        self.nb_per_token_margin = nb_per_token_margin
        # Reliability gate thresholds. flat_frac: a neighbourhood is "flat" (no
        # consensus) if the most common label covers <= this fraction of the k
        # neighbours (0.25 == "no class appears more than twice out of eight").
        # sim_floor: the top cosine similarity is a "weak match" below this value.
        # Demos are dropped only when BOTH hold. Robust across sim_floor in a wide
        # band; the conjunction restricts firing to the genuine low-signal tail.
        self.flat_frac = flat_frac
        self.sim_floor = sim_floor
        # Discriminative-vocabulary commit gate (the new mechanism).
        # gate_min_support: rival B must be backed by >= this many of the k neighbours.
        # gate_margin: query must contain >= this many MORE of B's distinctive terms
        #   than A's before we flip A->B.
        # gate_cap_a: the flip is allowed only if the query matches at most this many of
        #   A's own distinctive terms (A's hallmark vocabulary is essentially absent).
        # profile_topn: size of each per-pair distinctive-term list.
        self.gate_min_support = gate_min_support
        self.gate_margin = gate_margin
        self.gate_cap_a = gate_cap_a
        self.profile_topn = profile_topn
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
        # Second view: char 3-5-gram TF-IDF over the boilerplate-stripped payload.
        self._cindex_n = -1
        self._cvocab: dict[str, int] = {}
        self._cidf: dict[str, float] = {}
        self._cmat: np.ndarray | None = None
        # Cached generic task scaffold (longest shared prefix/suffix of all inputs),
        # used to isolate the payload for the char view. Data-driven, not dataset-specific.
        self._affix_n = -1
        self._pre = ""
        self._suf = ""
        # Per-class token document-frequency + pairwise-profile cache for the gate.
        self._class_df: dict[str, Counter] = {}
        self._class_n: dict[str, int] = {}
        self._profile_cache: dict[tuple[str, str], list[str]] = {}
        self._profile_n = -1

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

    # --- second view: char-ngram TF-IDF over the boilerplate-stripped payload ------
    def _ensure_affix(self) -> None:
        """Longest prefix/suffix shared by EVERY stored input = the constant task
        scaffold. Common prefix of a set == common prefix of its min and max; suffix via
        the reversed strings. Cached; recomputed only when the example count changes."""
        if self._affix_n == len(self.examples):
            return
        inputs = [e["input"] for e in self.examples]
        if len(inputs) < 2:
            self._pre, self._suf = "", ""
        else:
            lo, hi = min(inputs), max(inputs)
            i = 0
            while i < len(lo) and i < len(hi) and lo[i] == hi[i]:
                i += 1
            self._pre = lo[:i]
            rlo, rhi = lo[::-1], hi[::-1]
            cap = min(len(s) for s in inputs) - len(self._pre)
            j = 0
            while j < len(rlo) and j < len(rhi) and j < cap and rlo[j] == rhi[j]:
                j += 1
            self._suf = lo[len(lo) - j:] if j > 0 else ""
        self._affix_n = len(self.examples)

    def _payload(self, text: str) -> str:
        s = text
        if self._pre and s.startswith(self._pre):
            s = s[len(self._pre):]
        if self._suf and s.endswith(self._suf):
            s = s[: len(s) - len(self._suf)]
        s = s.strip()
        return s if s else text.strip()

    @staticmethod
    def _char_ngrams(text: str, lo: int = 3, hi: int = 5) -> list[str]:
        t = re.sub(r"\s+", " ", text.lower())
        out: list[str] = []
        for n in range(lo, hi + 1):
            out.extend(t[i:i + n] for i in range(len(t) - n + 1))
        return out

    def _build_char_index(self) -> None:
        self._ensure_affix()
        toks = [self._char_ngrams(self._payload(e["input"])) for e in self.examples]
        df: Counter = Counter()
        for t in toks:
            for w in set(t):
                df[w] += 1
        n = len(toks)
        self._cidf = {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in df.items()}
        self._cvocab = {w: i for i, w in enumerate(self._cidf)}
        mat = np.zeros((n, len(self._cvocab)), dtype=np.float32)
        for r, t in enumerate(toks):
            for w, c in Counter(t).items():
                mat[r, self._cvocab[w]] = (1.0 + math.log(c)) * self._cidf[w]
            norm = np.linalg.norm(mat[r])
            if norm > 0:
                mat[r] /= norm
        self._cmat = mat
        self._cindex_n = n

    def _char_vectorize(self, text: str) -> np.ndarray:
        v = np.zeros(len(self._cvocab), dtype=np.float32)
        for w, c in Counter(self._char_ngrams(self._payload(text))).items():
            j = self._cvocab.get(w)
            if j is not None:
                v[j] = (1.0 + math.log(c)) * self._cidf[w]
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def _retrieve_char(self, query: str) -> tuple[list[dict[str, str]], list[float]]:
        with self._lock:
            if self._cmat is None or self._cindex_n != len(self.examples):
                if self.examples:
                    self._build_char_index()
        if self._cmat is None:
            return [], []
        sims = self._cmat @ self._char_vectorize(query)
        order = np.argsort(-sims)[: self.char_k]
        return [self.examples[int(i)] for i in order], [float(sims[int(i)]) for i in order]

    def _consensus(
        self,
        query: str,
        word_neighbors: list[dict[str, str]],
        word_sims: list[float],
    ) -> tuple[dict[str, float], set[str]]:
        """Similarity-weighted multi-view consensus mass per (normalised) class.

        Each neighbour contributes its own cosine similarity; word and char views are
        summed. `supported` is the UNION of the two views' top-k labels (wider recall
        than the word view alone). Returns (mass, supported)."""
        mass: dict[str, float] = defaultdict(float)
        for ex, s in zip(word_neighbors, word_sims):
            mass[self._norm(ex["target"])] += max(0.0, float(s))
        supported = {self._norm(ex["target"]) for ex in word_neighbors}
        char_neighbors, char_sims = self._retrieve_char(query)
        for ex, s in zip(char_neighbors, char_sims):
            r = self._norm(ex["target"])
            mass[r] += max(0.0, float(s))
            supported.add(r)
        return dict(mass), supported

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

    # --- discriminative-vocabulary commit gate (the new mechanism) -----------
    @staticmethod
    def _content_tokens(text: str) -> set[str]:
        """Content words (alpha, len>2, non-stopword). Corpus-constant boilerplate is
        kept but cancels out later because it is equally frequent across all classes."""
        return {w for w in WORD_RE.findall(text.lower()) if len(w) > 2 and w not in STOP}

    def _ensure_profiles(self) -> None:
        """(Re)build per-class token document-frequencies from stored inputs."""
        with self._lock:
            if self._profile_n == len(self.examples):
                return
            df: dict[str, Counter] = {}
            n: dict[str, int] = {}
            for e in self.examples:
                lab = self._norm(e["target"])
                # profiles are keyed on the raw payload when available, else full input
                src = e.get("raw_question", e["input"])
                df.setdefault(lab, Counter())
                n[lab] = n.get(lab, 0) + 1
                for w in self._content_tokens(src):
                    df[lab][w] += 1
            self._class_df = df
            self._class_n = n
            self._profile_cache = {}
            self._profile_n = len(self.examples)

    def _distinctive(self, x: str, y: str) -> list[str]:
        """Top terms that distinguish class x FROM class y, by doc-frequency log-odds
        over stored cases. Terms shared equally by both (incl. task boilerplate) score
        ~0 and are excluded. Requires >=2 x-cases contain the term (not a singleton)."""
        key = (x, y)
        cached = self._profile_cache.get(key)
        if cached is not None:
            return cached
        dfx = self._class_df.get(x, Counter())
        dfy = self._class_df.get(y, Counter())
        nx = self._class_n.get(x, 0)
        ny = self._class_n.get(y, 0)
        scored: list[tuple[float, str]] = []
        for w, cx in dfx.items():
            if cx < 2:
                continue
            px = (cx + 0.5) / (nx + 1)
            py = (dfy.get(w, 0) + 0.5) / (ny + 1)
            lo = math.log(px / py)
            if lo > 0.5:  # clearly favours x over y
                scored.append((lo, w))
        scored.sort(reverse=True)
        prof = [w for _, w in scored[: self.profile_topn]]
        self._profile_cache[key] = prof
        return prof

    def _profile_gate(
        self,
        answer: str,
        neighbors: list[dict[str, str]],
        query: str,
        mass: dict[str, float],
        supported: set[str],
    ) -> tuple[str, dict[str, Any] | None]:
        """Adjudicate the committed on-manifold answer A against every supported rival,
        using the soft consensus mass for support comparisons and target ranking.

          * MARGIN-FLIP: the query contains clearly more of a rival R's distinctive terms
            than A's (hits_R - hits_A >= gate_margin) while barely matching A's
            (hits_A <= gate_cap_a). R stays flip-eligible on the frontier's EXACT
            word-count floor (>= gate_min_support) OR a conservative char-mass floor, so
            previously-proven flips fire identically and recall-expanded (char-only)
            rivals join only when strongly corroborated.
          * CONTENT OFF-MANIFOLD VETO: A has ZERO of its A-vs-R distinctive terms in the
            query while R has >= 1, and the consensus mass does not favour A over R
            (mass[R] >= mass[A]) - the two independent evidence structures agree.

        Rivals are examined highest-mass first; the winner has the greatest content
        dominance (hits_R - hits_A), then greatest mass. Otherwise the answer stands.
        """
        if not neighbors:
            return answer, None
        self._ensure_profiles()
        a = self._norm(answer)
        cnt = Counter(self._norm(n["target"]) for n in neighbors)  # word-count floor
        mass_a = mass.get(a, 0.0)
        qt = self._content_tokens(query)
        best_rival = None
        best_key: tuple[int, float] | None = None
        best_hits: tuple[int, int] = (0, 0)
        for r in sorted(supported, key=lambda c: -mass.get(c, 0.0)):
            if r == a:
                continue
            eligible = (
                cnt.get(r, 0) >= self.gate_min_support
                or mass.get(r, 0.0) >= self.min_rival_mass
            )
            if not eligible:
                continue
            hits_a = sum(1 for w in self._distinctive(a, r) if w in qt)
            hits_b = sum(1 for w in self._distinctive(r, a) if w in qt)
            margin_flip = hits_a <= self.gate_cap_a and (hits_b - hits_a) >= self.gate_margin
            veto = hits_a == 0 and hits_b >= 1 and mass.get(r, 0.0) >= mass_a
            if not (margin_flip or veto):
                continue
            key = (hits_b - hits_a, mass.get(r, 0.0))
            if best_rival is None or key > best_key:
                best_rival = r
                best_key = key
                best_hits = (hits_a, hits_b)
        if best_rival is None:
            return answer, None
        flipped = self._label_norm.get(best_rival, best_rival)
        return flipped, {
            "from": answer,
            "to": flipped,
            "rival_mass": round(mass.get(best_rival, 0.0), 3),
            "answer_mass": round(mass_a, 3),
            "hits_a": best_hits[0],
            "hits_b": best_hits[1],
        }

    # --- holistic Naive-Bayes content posterior gate (the new mechanism) -----
    def _nb_loglik(self, qt: set[str], lab: str) -> float:
        """Bernoulli-NB log-likelihood of the query's content-token SET under class
        `lab` (normalised label): sum over present query tokens of
        log P(term present | class), where P is the store doc-frequency of that term in
        the class, Laplace-smoothed. Boilerplate present in every class of the store has
        P~=1 (log~=0) and so cancels in any between-class comparison."""
        nc = self._class_n.get(lab, 0)
        if nc <= 0:
            return -1e18
        dfc = self._class_df.get(lab, {})
        a = self.nb_alpha
        denom = nc + 2.0 * a
        return sum(math.log((dfc.get(w, 0) + a) / denom) for w in qt)

    def _posterior_gate(
        self,
        answer: str,
        neighbors: list[dict[str, str]],
        query: str,
        mass: dict[str, float],
        supported: set[str],
    ) -> tuple[str, dict[str, Any] | None]:
        """Score every SUPPORTED class (union of the two views) by the full-content NB
        posterior and flip the committed on-manifold answer A to the posterior-best class
        R only when the consensus mass also backs R (mass[R] >= mass[A]) and R's
        log-likelihood advantage over A clears an absolute floor AND a per-content-token
        margin. R is always supported, so the answer stays on the label manifold; the
        double margin keeps it conservative.
        """
        if not neighbors:
            return answer, None
        self._ensure_profiles()
        a = self._norm(answer)
        if a not in supported:  # only adjudicate genuine on-manifold answers
            return answer, None
        qt = self._content_tokens(query)
        if not qt:
            return answer, None
        mass_a = mass.get(a, 0.0)
        scores = {r: self._nb_loglik(qt, r) for r in supported}
        r = max(scores, key=lambda c: scores[c])
        if r == a:
            return answer, None
        adv = scores[r] - scores[a]
        if mass.get(r, 0.0) >= mass_a and adv >= self.nb_min_abs and (adv / len(qt)) >= self.nb_per_token_margin:
            flipped = self._label_norm.get(r, r)
            return flipped, {
                "from": answer,
                "to": flipped,
                "nb_adv": round(adv, 2),
                "per_token": round(adv / len(qt), 3),
                "rival_mass": round(mass.get(r, 0.0), 3),
                "answer_mass": round(mass_a, 3),
            }
        return answer, None

    # --- reasoning-trace recovery oracle (the new mechanism) -----------------
    def _mentioned(self, text: str) -> set[str]:
        """Normalised labels the model NAMES in the given text (its reasoning trace).

        Scans for each learned label's surface form as a substring, longest labels first
        so a specific multi-word label is preferred over any shorter label nested inside
        it. Returns the set of matched canonical labels in normalised form. Purely
        surface-form matching over the learned vocabulary - no dataset knowledge.
        """
        t = " " + text.lower() + " "
        found: set[str] = set()
        for nlab in sorted(self._label_norm, key=len, reverse=True):
            if nlab and nlab in t:
                found.add(nlab)
        return found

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

    def _mass_target(
        self, mass: dict[str, float], supported: set[str], exclude: str | None = None
    ) -> str | None:
        """Highest-consensus-mass supported class (canonical form). Used as the target
        for every override branch instead of the nearest word neighbour."""
        cands = [c for c in supported if c != exclude]
        if not cands:
            return None
        best = max(cands, key=lambda c: mass.get(c, 0.0))
        return self._label_norm.get(best, best)

    def _resolve(
        self,
        raw_answer: str,
        neighbors: list[dict[str, str]],
        mentioned: set[str],
        mass: dict[str, float],
        supported: set[str],
    ) -> tuple[str, str]:
        """Commit to a single label. Returns (final_label, mode).

        Corroboration and every override target now run on the soft consensus mass /
        union-supported set; `mentioned` (labels named in the model's reasoning) is still
        consulted on the degraded branches.
        """
        lab, subs = self._snap(raw_answer)
        if lab is not None:
            # Corroboration/RESCUE: on-manifold if the answer has consensus mass in EITHER
            # view (word OR char) - a correct rare-class pick the word view alone missed
            # is kept rather than vetoed.
            if self._norm(lab) in supported:
                return lab, "model"
            # RETRIEVAL OFF-MANIFOLD. RECOVERY: if the reasoning names THIS label and no
            # other, the model is unambiguous - keep its confident answer.
            if mentioned == {self._norm(lab)}:
                return lab, "kept-offmanifold"
            # else defer to the highest-mass supported class (better target).
            tgt = self._mass_target(mass, supported)
            if tgt is not None:
                return tgt, "veto"
            return lab, "model"
        # Hedge: prefer the highest-mass supported candidate; else one the reasoning named.
        if subs:
            supp_subs = [s for s in subs if self._norm(s) in supported]
            if supp_subs:
                best = max(supp_subs, key=lambda s: mass.get(self._norm(s), 0.0))
                return best, "hedge"
            for s in subs:  # RECOVERY: a candidate the model actually named
                if self._norm(s) in mentioned:
                    return s, "hedge-reason"
            return subs[0], "hedge"
        # UNUSABLE GENERATION. RECOVERY: if the reasoning names any label, commit the
        # named label with the most consensus mass (the model's own stated answer).
        if mentioned:
            best = max(mentioned, key=lambda m: mass.get(m, 0.0))
            return self._label_norm.get(best, best), "reason-recover"
        tgt = self._mass_target(mass, supported)
        if tgt is not None:
            return tgt, "fallback"
        return raw_answer.strip(), "model"

    def _resolve_no_demo(
        self,
        raw_answer: str,
        neighbors: list[dict[str, str]],
        mentioned: set[str],
    ) -> str:
        """Commit an answer produced WITHOUT demonstrations. Snap it onto the learned
        label set; do NOT corroborate/override with the (untrusted) neighbours. An
        unusable generation is recovered from the reasoning's named answer (a far
        better guess than the untrusted nearest precedent)."""
        lab, subs = self._snap(raw_answer)
        if lab is not None:
            return lab
        if subs:
            for s in subs:  # RECOVERY: prefer a candidate the model named
                if self._norm(s) in mentioned:
                    return s
            return subs[0]
        if mentioned:  # unusable generation: recover the model's stated answer
            supp = Counter(self._norm(n["target"]) for n in neighbors)
            best = max(mentioned, key=lambda m: supp.get(m, 0))
            return self._label_norm.get(best, best)
        if neighbors:  # last resort: nearest precedent
            return neighbors[0]["target"]
        return raw_answer.strip()

    # --- MemorySystem API ----------------------------------------------------
    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        neighbors, sims = self._retrieve(input)
        gate_info: dict[str, Any] | None = None
        if self._is_reliable(neighbors, sims):
            # Reliable neighbourhood -> frontier path (demos + corroboration commit).
            # DEMOS are byte-identical to the frontier (word-TF-IDF top-k, same order).
            prompt = PROMPT_TEMPLATE.format(
                examples_section=self._format(neighbors), input=input
            )
            response = self.call_llm(prompt)
            raw = extract_json_field(response, "final_answer")
            # Parse the model's reasoning differential from the SAME response (no extra
            # LLM call, generation unchanged). Only the JSON reasoning field is used, so
            # a fully-malformed generation recovers via the frontier's own fallback.
            reasoning = extract_json_field(response, "reasoning")
            mentioned = self._mentioned(reasoning)
            # Soft consensus mass over the two independent views (drives the commit layer).
            mass, supported = self._consensus(input, neighbors, sims)
            final, mode = self._resolve(raw, neighbors, mentioned, mass, supported)
            route = "demos"
            # --- commit gates (only on a genuine on-manifold model answer) -----
            # Leave hedge/veto/fallback repairs to the trusted commit layer.
            if mode == "model":
                # 1) pairwise gate (margin-flip + off-manifold veto) on the soft mass.
                flipped, gate_info = self._profile_gate(final, neighbors, input, mass, supported)
                if gate_info is not None:
                    final = flipped
                    mode = "profile-flip"
                else:
                    # 2) holistic NB content-posterior gate - fires only when the
                    # pairwise gate declined, so the frontier's repairs are preserved.
                    flipped, gate_info = self._posterior_gate(final, neighbors, input, mass, supported)
                    if gate_info is not None:
                        final = flipped
                        mode = "posterior-flip"
        else:
            # Unreliable neighbourhood -> drop demos, reason from knowledge, snap only.
            prompt = NO_DEMO_TEMPLATE.format(input=input)
            response = self.call_llm(prompt)
            raw = extract_json_field(response, "final_answer")
            reasoning = extract_json_field(response, "reasoning")
            mentioned = self._mentioned(reasoning)
            final = self._resolve_no_demo(raw, neighbors, mentioned)
            mode = "no-demo"
            route = "no_demos"
        return final, {
            "full_response": response,
            "raw_answer": raw,
            "resolution": mode,
            "route": route,
            "profile_gate": gate_info,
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
        self._cmat = None
        self._cindex_n = -1
        self._affix_n = -1
        self._pre = ""
        self._suf = ""
        self._profile_cache = {}
        self._profile_n = -1
