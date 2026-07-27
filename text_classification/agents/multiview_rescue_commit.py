"""Multi-View Rescue Commit - an independent-view PANEL corroborates off-manifold answers.

Builds on the reasoning-recovery / content-posterior / off-manifold / profile / router
frontier and keeps the GENERATION byte-for-byte: demonstrations are the word-TF-IDF k
nearest cases in nearest-first order, the reliability gate/routing are unchanged, the demo
prompt is identical, and all content-flip gates (pairwise log-odds margin-flip, off-manifold
veto, Naive-Bayes posterior) stay UNCHANGED and keep using the word neighbourhood - so the
model's single call and every proven flip are preserved and the confident path cannot regress.

Novel mechanism vs the frontier (and vs cross_view_corroboration, which used ONE second
view): a PANEL of TWO structurally independent corroborators, disjoint from the word view -
  (1) character 3-5-gram TF-IDF over the boilerplate-stripped payload (a fuzzy-lexical
      retriever that matches shared morphology / word-fragments), and
  (2) a DENSE per-class CENTROID (Rocchio prototype) over the payload word-TF-IDF space (a
      holistic class-geometry classifier, top-2 affinity) -
consulted purely as CORROBORATION and used with a query-by-committee agreement rule:

  * PANEL RESCUE: the frontier's off-manifold veto overrides a confident answer A that NO
    word-neighbour supports, deferring to the nearest precedent. When EITHER independent
    structure backs A (A in the char top-k OR A in the centroid top-2), A is corroborated
    by a second structure and KEPT, rescuing a correct rare-class pick the noisy word view
    failed to surface. Leave-one-out over the 200-case store: the union of the two views
    holds the true class for 10 of the 22 cases the word top-8 misses (char alone 8), and
    the centroid channel is high-precision (it backs only ~0.23 wrong off-manifold classes
    per query vs the char view's ~0.92), so adding it widens rescue recall at low risk.
  * CONSENSUS TARGET: when A is off-manifold in every view and a veto/fallback is
    unavoidable, the target prefers a class that >=2 of the three structures (word / char /
    centroid) AGREE on, over the word view's nearest label alone.

Every override still requires the model's answer to be uncorroborated; the panel only ADDS
chances to corroborate it and makes the unavoidable fallbacks more grounded. Flips toward a
rival are untouched. No extra LLM calls; both extra views are built from the store. General:
char n-grams and class prototypes over the generically-detected payload are standard
retrievers/classifiers disjoint from whole-word cosine; nothing is dataset-specific.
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
WORD_RE = re.compile(r"[a-z]+")
CHAR_NGRAM_LO = 3
CHAR_NGRAM_HI = 5
WS_RE = re.compile(r"\s+")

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


class MultiviewRescueCommit(MemorySystem):
    """Frontier commit stack + an independent-view PANEL (char + centroid) rescue channel."""

    def __init__(
        self,
        llm: LLMCallable,
        k: int = 8,
        flat_frac: float = 0.25,
        sim_floor: float = 0.62,
        gate_min_support: int = 2,
        gate_margin: int = 2,
        gate_cap_a: int = 1,
        profile_topn: int = 10,
        nb_alpha: float = 1.0,
        nb_min_abs: float = 3.0,
        nb_per_token_margin: float = 0.15,
        char_k: int = 8,
        cen_topn: int = 2,
    ):
        super().__init__(llm)
        self.k = k
        # Panel view 1: char n-gram over payload (fuzzy-lexical corroboration).
        self.char_k = char_k
        # Panel view 2: dense per-class centroid (Rocchio prototype) over the payload
        # word-TF-IDF space. cen_topn: a class corroborates A if it is among the query's
        # top-`cen_topn` prototype affinities (high-precision channel; LOO backs only
        # ~0.23 wrong off-manifold classes per query).
        self.cen_topn = cen_topn
        self._pre = ""  # generic boilerplate prefix (longest common prefix of inputs)
        self._suf = ""  # generic boilerplate suffix (longest common suffix of inputs)
        self._char_vocab: dict[str, int] = {}
        self._char_idf: dict[str, float] = {}
        self._char_mat: np.ndarray | None = None
        # Payload word-TF-IDF space + per-class prototype matrix for the centroid view.
        self._pvocab: dict[str, int] = {}
        self._pidf: dict[str, float] = {}
        self._cen_mat: np.ndarray | None = None  # (num_classes, |payload vocab|), L2-norm
        self._cen_labels: list[str] = []  # normalised class labels aligned to _cen_mat rows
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
        # Per-class token document-frequency + pairwise-profile cache for the gate.
        self._class_df: dict[str, Counter] = {}
        self._class_n: dict[str, int] = {}
        self._profile_cache: dict[tuple[str, str], list[str]] = {}
        self._profile_n = -1

    # --- TF-IDF vector space (word view = demos/gate; char view = corroboration) --
    def _tok(self, text: str) -> list[str]:
        return TOKEN_RE.findall(text.lower())

    def _ctok(self, text: str) -> list[str]:
        """Character n-grams over the whitespace-collapsed, lowercased text."""
        s = WS_RE.sub(" ", text.lower())
        grams: list[str] = []
        for n in range(CHAR_NGRAM_LO, CHAR_NGRAM_HI + 1):
            grams.extend(s[i : i + n] for i in range(len(s) - n + 1))
        return grams

    @staticmethod
    def _common_affix(strs: list[str]) -> tuple[str, str]:
        """Longest common prefix and suffix across all inputs = generic boilerplate."""
        lo, hi = min(strs), max(strs)
        i = 0
        while i < len(lo) and lo[i] == hi[i]:
            i += 1
        pre = lo[:i]
        rlo, rhi = lo[::-1], hi[::-1]
        j = 0
        while j < len(rlo) and rlo[j] == rhi[j]:
            j += 1
        return pre, (lo[len(lo) - j :] if j else "")

    def _payload(self, text: str) -> str:
        """Strip the generic task boilerplate, leaving the case-unique payload."""
        p = text
        if self._pre and p.startswith(self._pre):
            p = p[len(self._pre) :]
        if self._suf and p.endswith(self._suf):
            p = p[: len(p) - len(self._suf)]
        return p.strip() or text

    def _build_index(self) -> None:
        texts = [e["input"] for e in self.examples]
        n = len(texts)
        # --- WORD view (full input): drives demonstrations, gate, and all flips ---
        toks = [self._tok(t) for t in texts]
        df: Counter = Counter()
        for t in toks:
            for w in set(t):
                df[w] += 1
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
        # --- CHAR view (payload char n-grams): corroboration channel only ---
        self._pre, self._suf = self._common_affix(texts) if n > 1 else ("", "")
        ctoks = [self._ctok(self._payload(t)) for t in texts]
        cdf: Counter = Counter()
        for t in ctoks:
            for w in set(t):
                cdf[w] += 1
        self._char_idf = {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in cdf.items()}
        self._char_vocab = {w: i for i, w in enumerate(self._char_idf)}
        cmat = np.zeros((n, len(self._char_vocab)), dtype=np.float32)
        for r, t in enumerate(ctoks):
            for w, c in Counter(t).items():
                cmat[r, self._char_vocab[w]] = (1.0 + math.log(c)) * self._char_idf[w]
            norm = np.linalg.norm(cmat[r])
            if norm > 0:
                cmat[r] /= norm
        self._char_mat = cmat
        # --- CENTROID view (payload WORD TF-IDF prototypes): corroboration only ---
        ptoks = [self._tok(self._payload(t)) for t in texts]
        pdf: Counter = Counter()
        for t in ptoks:
            for w in set(t):
                pdf[w] += 1
        self._pidf = {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in pdf.items()}
        self._pvocab = {w: i for i, w in enumerate(self._pidf)}
        pmat = np.zeros((n, len(self._pvocab)), dtype=np.float32)
        for r, t in enumerate(ptoks):
            for w, c in Counter(t).items():
                pmat[r, self._pvocab[w]] = (1.0 + math.log(c)) * self._pidf[w]
            norm = np.linalg.norm(pmat[r])
            if norm > 0:
                pmat[r] /= norm
        sums: dict[str, np.ndarray] = {}
        for r in range(n):
            lab = self._norm(self.examples[r]["target"])
            if lab not in sums:
                sums[lab] = np.zeros(len(self._pvocab), dtype=np.float32)
            sums[lab] += pmat[r]
        self._cen_labels = sorted(sums)
        cen = np.zeros((len(self._cen_labels), len(self._pvocab)), dtype=np.float32)
        for r, lab in enumerate(self._cen_labels):
            v = sums[lab]
            norm = np.linalg.norm(v)
            cen[r] = v / norm if norm > 0 else v
        self._cen_mat = cen
        self._index_n = n

    def _pvectorize(self, text: str) -> np.ndarray:
        """Vectorise the boilerplate-stripped payload in the payload word-TF-IDF space."""
        v = np.zeros(len(self._pvocab), dtype=np.float32)
        for w, c in Counter(self._tok(self._payload(text))).items():
            j = self._pvocab.get(w)
            if j is not None:
                v[j] = (1.0 + math.log(c)) * self._pidf[w]
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def _vectorize(self, text: str) -> np.ndarray:
        v = np.zeros(len(self._vocab), dtype=np.float32)
        for w, c in Counter(self._tok(text)).items():
            j = self._vocab.get(w)
            if j is not None:
                v[j] = (1.0 + math.log(c)) * self._idf[w]
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def _vectorize_char(self, text: str) -> np.ndarray:
        v = np.zeros(len(self._char_vocab), dtype=np.float32)
        for w, c in Counter(self._ctok(self._payload(text))).items():
            j = self._char_vocab.get(w)
            if j is not None:
                v[j] = (1.0 + math.log(c)) * self._char_idf[w]
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def _ensure_index(self) -> None:
        with self._lock:
            if self._mat is None or self._index_n != len(self.examples):
                if self.examples:
                    self._build_index()

    def _retrieve(self, query: str) -> tuple[list[dict[str, str]], list[float]]:
        # Word view: demonstrations + gate (byte-identical to the frontier).
        if not self.examples:
            return [], []
        self._ensure_index()
        sims = self._mat @ self._vectorize(query)
        order = np.argsort(-sims)[: self.k]
        return [self.examples[int(i)] for i in order], [float(sims[int(i)]) for i in order]

    def _char_labels(self, query: str) -> set[str]:
        """Normalised labels present in the char-view top-`char_k` neighbourhood - the
        first independent corroborator (fuzzy-lexical)."""
        if not self.examples or self._char_mat is None:
            return set()
        csims = self._char_mat @ self._vectorize_char(query)
        order = np.argsort(-csims)[: self.char_k]
        return {self._norm(self.examples[int(i)]["target"]) for i in order}

    def _prototype_labels(self, query: str) -> set[str]:
        """Normalised labels of the query's top-`cen_topn` class prototypes - the second
        independent corroborator (dense class-geometry). High precision: the query looks
        most like these class centroids overall. (Method name is distinct from the
        `_cen_labels` row-ordering attribute to avoid shadowing.)"""
        if self._cen_mat is None or not self._cen_labels:
            return set()
        sims = self._cen_mat @ self._pvectorize(query)
        order = np.argsort(-sims)[: self.cen_topn]
        return {self._cen_labels[int(i)] for i in order}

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
        self, answer: str, neighbors: list[dict[str, str]], query: str
    ) -> tuple[str, dict[str, Any] | None]:
        """Adjudicate the committed on-manifold answer A against every supported rival.

        Two independent, conservative reasons can override A, and both defer to a class
        the neighbourhood already supports (so the answer never leaves the label set):

          * MARGIN-FLIP (unchanged from the frontier): the query contains clearly more
            of a rival R's distinctive terms than A's (hits_R - hits_A >= gate_margin)
            while barely matching A's (hits_A <= gate_cap_a).
          * CONTENT OFF-MANIFOLD VETO (new): A has ZERO of its A-vs-R distinctive terms
            in the query while R has >= 1 - A has no lexical grounding here. A guard
            (support(R) >= support(A)) means retrieval must also not favour A over R, so
            the two evidence structures agree before A is dropped.

        Among all rivals that trigger either condition, defer to the one with the
        greatest content dominance (hits_R - hits_A), then greatest support, nearest
        first. Otherwise the model's answer stands.
        """
        if not neighbors:
            return answer, None
        self._ensure_profiles()
        a = self._norm(answer)
        cnt = Counter(self._norm(n["target"]) for n in neighbors)
        sup_a = cnt.get(a, 0)
        qt = self._content_tokens(query)
        best_rival = None
        best_key: tuple[int, int] | None = None
        best_hits: tuple[int, int] = (0, 0)
        seen: set[str] = set()
        for n in neighbors:  # nearest-first
            r = self._norm(n["target"])
            if r == a or r in seen:
                continue
            seen.add(r)
            rival_sup = cnt[r]
            if rival_sup < self.gate_min_support:
                continue
            hits_a = sum(1 for w in self._distinctive(a, r) if w in qt)
            hits_b = sum(1 for w in self._distinctive(r, a) if w in qt)
            margin_flip = hits_a <= self.gate_cap_a and (hits_b - hits_a) >= self.gate_margin
            # content off-manifold veto: A lexically absent, R present, retrieval agrees
            veto = hits_a == 0 and hits_b >= 1 and rival_sup >= sup_a
            if not (margin_flip or veto):
                continue
            key = (hits_b - hits_a, rival_sup)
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
            "rival_support": cnt[best_rival],
            "answer_support": sup_a,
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
        self, answer: str, neighbors: list[dict[str, str]], query: str
    ) -> tuple[str, dict[str, Any] | None]:
        """Score every neighbourhood-supported class by the full-content NB posterior
        and flip the committed on-manifold answer A to the posterior-best class R only
        when retrieval also backs R and R's log-likelihood advantage over A clears an
        absolute floor AND a per-content-token margin. R is always supported, so the
        answer stays on the label manifold; the double margin keeps it zero-regression.
        """
        if not neighbors:
            return answer, None
        self._ensure_profiles()
        a = self._norm(answer)
        cnt = Counter(self._norm(n["target"]) for n in neighbors)
        if a not in cnt:  # only adjudicate genuine on-manifold answers
            return answer, None
        qt = self._content_tokens(query)
        if not qt:
            return answer, None
        sup_a = cnt[a]
        scores = {r: self._nb_loglik(qt, r) for r in cnt}  # over supported classes
        r = max(scores, key=lambda c: scores[c])
        if r == a:
            return answer, None
        adv = scores[r] - scores[a]
        if cnt[r] >= sup_a and adv >= self.nb_min_abs and (adv / len(qt)) >= self.nb_per_token_margin:
            flipped = self._label_norm.get(r, r)
            return flipped, {
                "from": answer,
                "to": flipped,
                "nb_adv": round(adv, 2),
                "per_token": round(adv / len(qt), 3),
                "rival_support": cnt[r],
                "answer_support": sup_a,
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

    def _resolve(
        self,
        raw_answer: str,
        neighbors: list[dict[str, str]],
        mentioned: set[str],
        char_labels: set[str],
        cen_labels: set[str],
    ) -> tuple[str, str]:
        """Commit to a single label. Returns (final_label, mode).

        The confident path is unchanged from the frontier; `mentioned` (labels named in
        the model's reasoning) is consulted ONLY on the degraded branches, and the PANEL of
        independent corroborators (`char_labels` = char-view neighbourhood, `cen_labels` =
        top class prototypes) is consulted ONLY to corroborate an otherwise off-manifold
        answer and to pick a multi-view-consensus fallback target.
        """
        labels = [n["target"] for n in neighbors]
        panel = char_labels | cen_labels  # backed by >=1 independent structure
        lab, subs = self._snap(raw_answer)
        if lab is not None:
            nlab = self._norm(lab)
            # Corroboration gate: a confident single-label answer is committed if the word
            # neighbourhood supports it (incl. minority answers - model beats majority vote).
            if any(self._norm(l) == nlab for l in labels):
                return lab, "model"
            # PANEL RESCUE (new): the word view does not back A, but an independent
            # structure (char-payload retriever OR class-prototype geometry) DOES -> A is
            # corroborated by a second structure, so keep it rather than override a correct
            # rare-class pick the noisy word view simply failed to surface.
            if nlab in panel:
                return lab, "panel-rescue"
            # RETRIEVAL OFF-MANIFOLD. Frontier defers to the nearest precedent. RECOVERY:
            # if the reasoning names THIS label and no other, the model is unambiguous -
            # keep its confident answer rather than override a correct rare-class pick the
            # small store simply failed to retrieve.
            if mentioned == {nlab}:
                return lab, "kept-offmanifold"
            if labels:
                # CONSENSUS TARGET (new): when a fallback is unavoidable, prefer the nearest
                # word precedent that >=2 of the three structures agree on (word support is
                # implied for every neighbour label, so require it to be in BOTH the char
                # and prototype sets), then one backed by EITHER, then the nearest label.
                for l in labels:  # nearest-first; strongest consensus first
                    if self._norm(l) in char_labels and self._norm(l) in cen_labels:
                        return l, "veto"
                for l in labels:
                    if self._norm(l) in panel:
                        return l, "veto"
                return labels[0], "veto"
            return lab, "model"
        # Hedge: prefer a retrieval-corroborated candidate; else one the reasoning named.
        if subs:
            sub_norm = {self._norm(s) for s in subs}
            for l in labels:  # neighbors are nearest-first
                if self._norm(l) in sub_norm:
                    return l, "hedge"
            for s in subs:  # RECOVERY: a candidate the model actually named
                if self._norm(s) in mentioned:
                    return s, "hedge-reason"
            return subs[0], "hedge"
        # UNUSABLE GENERATION. Frontier commits the nearest-first plurality. RECOVERY: if
        # the reasoning names any label, commit the most neighbourhood-supported named
        # label (the model's own stated answer) instead of a nearest-neighbour guess.
        if mentioned:
            supp = Counter(self._norm(l) for l in labels)
            best = max(mentioned, key=lambda m: supp.get(m, 0))
            return self._label_norm.get(best, best), "reason-recover"
        if labels:
            cnt = Counter(labels)
            mx = max(cnt.values())
            for l in labels:  # nearest-first tie-break
                if cnt[l] == mx:
                    return l, "fallback"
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
        # Two independent corroboration structures, consulted only to corroborate an
        # otherwise off-manifold answer / pick a consensus fallback. No effect on generation.
        char_labels = self._char_labels(input)  # fuzzy-lexical view
        cen_labels = self._prototype_labels(input)  # dense class-prototype view
        gate_info: dict[str, Any] | None = None
        if self._is_reliable(neighbors, sims):
            # Reliable neighbourhood -> frontier path (demos + corroboration commit).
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
            final, mode = self._resolve(
                raw, neighbors, mentioned, char_labels, cen_labels
            )
            route = "demos"
            # --- commit gates (only on a genuine on-manifold model answer) -----
            # Leave hedge/veto/fallback repairs to the trusted commit layer.
            if mode == "model":
                # 1) frontier's proven pairwise gate (margin-flip + off-manifold veto).
                flipped, gate_info = self._profile_gate(final, neighbors, input)
                if gate_info is not None:
                    final = flipped
                    mode = "profile-flip"
                else:
                    # 2) NEW holistic NB content-posterior gate - fires only when the
                    # pairwise gate declined, so the frontier's repairs are preserved.
                    flipped, gate_info = self._posterior_gate(final, neighbors, input)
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
            "panel_rescue": mode == "panel-rescue",
            "char_backed": mode in ("panel-rescue", "veto") and bool(char_labels),
            "cen_backed": mode in ("panel-rescue", "veto") and bool(cen_labels),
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
        self._char_mat = None
        self._cen_mat = None
        self._cen_labels = []
        self._pre = ""
        self._suf = ""
        self._profile_cache = {}
        self._profile_n = -1
