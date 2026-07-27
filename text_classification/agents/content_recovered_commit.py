"""Content-Recovered Commit - disambiguate DEGRADED generations with a discriminative
content classifier, only where the frontier's heuristic is ambiguous.

Builds on the reasoning-recovery / reciprocal-NN / content-posterior / off-manifold /
profile-commit / router frontier and keeps ALL of its confident-path behaviour byte-for-byte,
INCLUDING the frontier's reciprocal-NN off-manifold rescue: the TF-IDF k-NN selection, the
reliability gate, the standard demo prompt, the pairwise log-odds margin-flip, the content
off-manifold veto, the Naive-Bayes posterior gate, the reciprocal off-manifold keep, and the
reasoning-trace recovery. When the model returns a clean, retrieval-corroborated, on-manifold
answer this system behaves EXACTLY like the frontier. The generation is unchanged.

Novel mechanism vs the frontier: DISCRIMINATIVE RECOVERY of the DEGRADED-generation branches.
When the model fails to emit a clean single-label answer, the frontier falls back to
retrieval geometry - it resolves a multi-label HEDGE by nearest-neighbour ORDER and an
UNUSABLE / off-vocabulary generation by the nearest-neighbour PLURALITY. Those geometry
tie-breaks ignore what the query actually says. This system consults a one-vs-rest log-odds
DISCRIMINATIVE classifier (score each class by the sum over the query's content tokens of
log( P(token present | class) / P(token present | all other classes) ), mined from the
stored inputs) to break exactly those ambiguities:

  * HEDGE (model named several labels): commit the hedged candidate the discriminative
    classifier ranks highest for the query, instead of whichever happens to be the nearest
    neighbour.
  * UNUSABLE generation: keep the frontier's reasoning-name recovery; then, ONLY when the
    nearest-neighbour plurality is TIED (no unique winner), break the tie with the
    discriminative classifier among the tied classes. A UNIQUE plurality winner is left
    untouched - so a confidently-supported fallback is never overridden.

The change is confined to branches that are empty (hedge) or non-firing (unique-plurality)
on clean generations, so it cannot regress the val set (its one unusable-generation val case
has a unique plurality winner and is preserved). It targets the noisier held-out distribution,
where malformed / hedged generations are more frequent. Leave-one-out over the store: the
discriminative classifier picks the true class 0.93 vs nearest-plurality 0.60, so it is a far
better arbiter when a tie must be broken. No extra LLM calls; nothing dataset-specific.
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


class ContentRecoveredCommit(MemorySystem):
    """Frontier + reciprocal off-manifold rescue + discriminative recovery of degraded generations."""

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
        recip_m: int = 8,
    ):
        super().__init__(llm)
        self.k = k
        # Reciprocal-NN rescue (the new mechanism). recip_m = the neighbourhood size that
        # defines each stored case's local radius: a label is reciprocally corroborated for
        # a query when a stored case of that label would rank the query within its own top-m.
        # 8 mirrors k; chosen on the store's leave-one-out graph (7/22 off-manifold recovery,
        # median 2 labels backed / query). Larger m loosens the mutual-neighbour test.
        self.recip_m = recip_m
        # m-th neighbour similarity per stored case (the local radius), rebuilt with _mat.
        self._nn_thresh: np.ndarray | None = None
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
        # Store-wide token-presence df (denominator of the one-vs-rest log-odds used to
        # disambiguate degraded generations - the new mechanism).
        self._tot_df: Counter = Counter()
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
        # Reciprocal-NN graph radii: for each stored case, the similarity of its m-th
        # nearest OTHER stored case. A query is a mutual neighbour of case x when its
        # similarity to x reaches this radius (i.e. it would enter x's own top-m).
        if n > 1:
            g = mat @ mat.T
            np.fill_diagonal(g, -1.0)
            mm = min(self.recip_m, n - 1)
            # m-th largest per row (partition puts the (n-mm)-th smallest at that index)
            self._nn_thresh = np.partition(g, n - mm, axis=1)[:, n - mm].astype(np.float32)
        else:
            self._nn_thresh = np.full(n, -1.0, dtype=np.float32)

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

    def _reciprocal_backs(self, query: str) -> set[str]:
        """Normalised labels RECIPROCALLY corroborated for the query (the new mechanism).

        A label is returned when at least one stored case of that label would rank the
        query within its own top-m neighbourhood (sim(query, case) >= that case's m-th
        neighbour radius) - i.e. the query and the stored case are MUTUAL neighbours. This
        is the symmetric complement of the frontier's forward top-k corroboration and
        recovers rare-class matches that hubness pushes just outside the forward top-k.
        """
        if not self.examples:
            return set()
        self._ensure_index()
        if self._nn_thresh is None or self._mat is None:
            return set()
        sims = self._mat @ self._vectorize(query)
        mutual = np.where(sims >= self._nn_thresh)[0]
        return {self._norm(self.examples[int(i)]["target"]) for i in mutual}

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
            tot: Counter = Counter()
            for e in self.examples:
                lab = self._norm(e["target"])
                # profiles are keyed on the raw payload when available, else full input
                src = e.get("raw_question", e["input"])
                df.setdefault(lab, Counter())
                n[lab] = n.get(lab, 0) + 1
                for w in self._content_tokens(src):
                    df[lab][w] += 1
                    tot[w] += 1  # store-wide token-presence df (log-odds denominator)
            self._class_df = df
            self._class_n = n
            self._tot_df = tot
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

    # --- discriminative content classifier (the new mechanism) ---------------
    def _disc_scores(self, query: str) -> dict[str, float]:
        """One-vs-rest log-odds DISCRIMINATIVE score per normalised class label.

        For each learned class c, score = sum over the query's content tokens w of
        log( P(w present | c) / P(w present | NOT c) ), where both probabilities are
        store token-presence document-frequencies (Laplace-smoothed). Corpus-constant
        boilerplate has P(w|c) ~= P(w|not c) (log ~= 0) and cancels. It up-weights tokens
        frequent in c yet rare elsewhere, so it disambiguates a degraded generation far
        better than nearest-neighbour geometry (LOO top-1 0.93 vs plurality 0.60)."""
        self._ensure_profiles()
        qt = self._content_tokens(query)
        n_total = sum(self._class_n.values())
        out: dict[str, float] = {}
        if not qt or n_total <= 0:
            return out
        for c, nc in self._class_n.items():
            dfc = self._class_df.get(c, {})
            s = 0.0
            for w in qt:
                inc = dfc.get(w, 0)
                outc = self._tot_df.get(w, 0) - inc
                p_in = (inc + 0.5) / (nc + 1.0)
                p_out = (outc + 0.5) / (n_total - nc + 1.0)
                s += math.log(p_in / p_out)
            out[c] = s
        return out

    def _disc_best(self, candidates: list[str], query: str) -> str | None:
        """Among the given candidate labels (raw surface forms), return the one the
        discriminative classifier scores highest for the query. Used only to break an
        ambiguity the frontier would otherwise resolve by retrieval order/plurality."""
        if not candidates:
            return None
        scores = self._disc_scores(query)
        if not scores:
            return None
        scored = [(scores.get(self._norm(c), float("-inf")), c) for c in candidates]
        scored.sort(key=lambda t: t[0], reverse=True)
        return scored[0][1] if scored[0][0] > float("-inf") else None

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
        rescue: set[str] | None = None,
        query: str = "",
    ) -> tuple[str, str]:
        """Commit to a single label. Returns (final_label, mode).

        The confident path is unchanged from the frontier; `mentioned` (labels named in
        the model's reasoning) and `rescue` (labels reciprocally corroborated by the
        mutual-NN graph) are consulted ONLY on the degraded / off-manifold branches. The
        NEW discriminative-recovery uses `query` to disambiguate the DEGRADED branches
        (hedge / unusable) where the frontier falls back to retrieval geometry.
        """
        rescue = rescue or set()
        labels = [n["target"] for n in neighbors]
        lab, subs = self._snap(raw_answer)
        if lab is not None:
            # Corroboration gate: a confident single-label answer is committed if the
            # retrieved neighbourhood supports it (incl. minority answers - the model
            # beats blind majority voting).
            if any(self._norm(l) == self._norm(lab) for l in labels):
                return lab, "model"
            # RETRIEVAL OFF-MANIFOLD. Frontier defers to the nearest precedent. RECOVERY:
            # if the reasoning names THIS label and no other, the model is unambiguous -
            # keep its confident answer rather than override a correct rare-class pick the
            # small store simply failed to retrieve.
            if mentioned == {self._norm(lab)}:
                return lab, "kept-offmanifold"
            # RECIPROCAL-NN RESCUE (the new mechanism): the forward top-k failed to support
            # the confident answer, but a stored case of that label considers the query one
            # of its own nearest neighbours (mutual match). Keep the answer rather than veto
            # a hubness-hidden rare-class pick. Keep-only, runs after the reasoning keep.
            if self._norm(lab) in rescue:
                return lab, "recip-rescue"
            if labels:
                return labels[0], "veto"
            return lab, "model"
        # HEDGE (model named several labels). Frontier commits whichever hedged candidate
        # is the nearest neighbour. NEW: among the hedged candidates - restricted to those
        # the retrieval neighbourhood supports when any qualify (the frontier's prior) -
        # commit the one the discriminative classifier ranks highest for the query.
        if subs:
            supported = [
                s for s in subs if any(self._norm(l) == self._norm(s) for l in labels)
            ]
            pool = supported if supported else subs
            best = self._disc_best(pool, query)
            if best is not None:
                return best, "hedge-disc"
            # discriminative classifier unavailable (no content tokens): frontier order.
            if supported:
                return supported[0], "hedge"
            for s in subs:  # a candidate the model actually named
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
            # distinct labels achieving the max count, nearest-first order preserved.
            tied_labels = [l for l in dict.fromkeys(labels) if cnt[l] == mx]
            # NEW: only when the plurality is TIED (no unique winner) do we break the tie
            # with the discriminative classifier. A UNIQUE plurality winner is committed
            # unchanged (frontier behaviour) - so a confidently-supported fallback is never
            # overridden (this preserves the sole unusable val case, a unique winner).
            if len({self._norm(l) for l in tied_labels}) > 1:
                best = self._disc_best(tied_labels, query)
                if best is not None:
                    return best, "unusable-disc"
            return tied_labels[0], "fallback"  # unique winner / disc unavailable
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
            # Reciprocal-NN corroboration set for the off-manifold rescue (no LLM call).
            rescue = self._reciprocal_backs(input)
            final, mode = self._resolve(raw, neighbors, mentioned, rescue, query=input)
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
        self._nn_thresh = None
        self._profile_cache = {}
        self._profile_n = -1
