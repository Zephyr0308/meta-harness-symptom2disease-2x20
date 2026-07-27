"""Distilled-Keyword Commit - LLM-distilled discriminators applied in the commit layer.

Builds on the profile-commit / router frontier and keeps ALL of its prediction
machinery byte-for-byte: the TF-IDF k-NN selection, the reliability gate, the standard
demo prompt (NO injection - the generation is unchanged), the snap/corroboration/hedge/
fallback commit layer, and the deterministic log-odds discriminative-vocabulary gate.
The no-demo tail is untouched.

Novel mechanism vs the frontier: a new LEARNING STRATEGY paired with a deterministic
commit gate. A previous system (contrastive-pair lessons) distilled LLM discriminators
for confusable class pairs and INJECTED them into the prompt - and regressed, because
changing the prompt changed the model's generation on cases it had been getting right.
This system tests the complementary hypothesis: the distilled KNOWLEDGE is useful, but
it must be applied in the COMMIT layer, never the prompt.

At learn time it (1) mines empirically confusable class pairs by leave-one-out over the
store (pairs that repeatedly CO-DOMINATE a case's own k-NN neighbourhood - data-driven,
general), then (2) for each pair {X, Y} makes ONE grounded LLM call that reads a few
confirmed cases of each and returns two STRUCTURED keyword sets: the terms typical of
X but not Y, and of Y but not X. These become a small library of discriminative keyword
lists (bounded one-time learn-time cost).

At predict time, on the reliable path only, AFTER the frontier's log-odds gate has had
its say, a deterministic keyword gate runs: if the committed answer A and a
neighbourhood-supported rival R (support >= min_support) form a mined pair, count how
many of each side's distilled keywords appear in the query; flip A->R only if the query
matches clearly more of R's keywords than A's (hits_R - hits_A >= margin, hits_A <= cap)
AND retrieval also does not favour A (support(R) >= support(A)). The flip target is a
supported class, so the answer stays on the label manifold; the store-corroboration
guard stops the LLM's clinical keywords from overriding a well-grounded answer.

Why it is principled and general: pairs are discovered from the data (no dataset
hardcoding), keyword sets are authored by the LLM from the store's own confirmed cases,
and firing is triggered purely by which supported classes are live. The model's answer
is never perturbed - the distilled knowledge only adjudicates a post-generation commit.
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

# Learn-time prompt that distils STRUCTURED discriminative keyword sets (not prose) from
# real confirmed cases of two easily-confused categories. Grounded in the cases so it
# captures the store's own convention; general (no dataset assumptions in the template).
KEYWORD_TEMPLATE = """You are comparing two easily-confused categories using CONFIRMED past cases.
List the distinguishing KEYWORDS for each so they can be told apart.

Confirmed "{x}" cases:
{x_cases}

Confirmed "{y}" cases:
{y_cases}

Give single words or short (<=2 word) phrases, lowercase, each typical of ONE category and not
the other, drawn from the vocabulary these cases use. Respond ONLY in JSON:
{{"x_keywords": ["...", "..."], "y_keywords": ["...", "..."]}}"""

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


class DistilledKeywordCommit(MemorySystem):
    """Router frontier + log-odds gate + an LLM-distilled-keyword commit gate."""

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
        max_pairs: int = 8,
        min_cooc: int = 3,
        cases_per_class: int = 5,
        kw_margin: int = 2,
        kw_cap: int = 1,
    ):
        super().__init__(llm)
        # Distilled-keyword settings (the new mechanism).
        # max_pairs: cap on distilled pairs (bounds one-time learn-time LLM calls).
        # min_cooc: a pair must co-dominate this many LOO neighbourhoods to qualify.
        # cases_per_class: exemplars per class shown to the keyword distiller.
        # kw_margin / kw_cap: query must match >= kw_margin more of the rival's keywords
        #   than the answer's, while matching <= kw_cap of the answer's, to flip.
        self.max_pairs = max_pairs
        self.min_cooc = min_cooc
        self.cases_per_class = cases_per_class
        self.kw_margin = kw_margin
        self.kw_cap = kw_cap
        # Distilled keyword library, keyed by frozenset({norm_x, norm_y}) ->
        # {norm_x: [kw...], norm_y: [kw...]}. Built once on first predict.
        self._keywords: dict[frozenset, dict[str, list[str]]] = {}
        self._keywords_built_n = -1
        self.k = k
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
        """Flip the committed answer A to the strongest rival B iff the query's own
        vocabulary points to B (>= margin more distinctive B-terms than A-terms) and
        barely matches A (<= cap A-terms). B must have real neighbourhood support."""
        if not neighbors:
            return answer, None
        self._ensure_profiles()
        a = self._norm(answer)
        cnt = Counter(self._norm(n["target"]) for n in neighbors)
        # strongest rival by support, nearest-first tie-break
        rival = None
        rival_sup = 0
        for n in neighbors:
            ln = self._norm(n["target"])
            if ln != a and cnt[ln] > rival_sup:
                rival, rival_sup = ln, cnt[ln]
        if rival is None or rival_sup < self.gate_min_support:
            return answer, None
        qt = self._content_tokens(query)
        prof_a = self._distinctive(a, rival)
        prof_b = self._distinctive(rival, a)
        hits_a = sum(1 for w in prof_a if w in qt)
        hits_b = sum(1 for w in prof_b if w in qt)
        if hits_a <= self.gate_cap_a and (hits_b - hits_a) >= self.gate_margin:
            flipped = self._label_norm.get(rival, rival)
            return flipped, {
                "from": answer,
                "to": flipped,
                "rival_support": rival_sup,
                "hits_a": hits_a,
                "hits_b": hits_b,
            }
        return answer, None

    # --- learn-time distilled-keyword library (the new mechanism) ------------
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

    @staticmethod
    def _parse_keyword_lists(text: str) -> tuple[list[str], list[str]]:
        """Pull the two keyword arrays out of the distiller's JSON response, robustly."""

        def grab(field: str) -> list[str]:
            m = re.search(rf'"{field}"\s*:\s*\[(.*?)\]', text, re.S)
            if not m:
                return []
            items = re.findall(r'"([^"]+)"|\'([^\']+)\'', m.group(1))
            return [(a or b).strip().lower() for a, b in items if (a or b).strip()]

        return grab("x_keywords"), grab("y_keywords")

    def _build_keywords(self) -> None:
        """Distil one structured keyword pair per mined confusable pair via a single
        grounded LLM call. Done once, under the lock, so concurrent first-predict
        workers all see a complete library (<= max_pairs one-time LLM calls)."""
        self._ensure_index()  # build TF-IDF index OUTSIDE the lock (it locks internally)
        with self._lock:
            if self._keywords_built_n == len(self.examples):
                return
            lib: dict[frozenset, dict[str, list[str]]] = {}
            for nx, ny in self._mine_confusable_pairs():
                x_cases = self._class_examples(nx, self.cases_per_class)
                y_cases = self._class_examples(ny, self.cases_per_class)
                if not x_cases or not y_cases:
                    continue
                prompt = KEYWORD_TEMPLATE.format(
                    x=self._label_norm.get(nx, nx),
                    y=self._label_norm.get(ny, ny),
                    x_cases="\n".join(f"- {c}" for c in x_cases),
                    y_cases="\n".join(f"- {c}" for c in y_cases),
                )
                try:
                    xk, yk = self._parse_keyword_lists(self.call_llm(prompt))
                except Exception:
                    xk, yk = [], []
                if xk and yk:
                    lib[frozenset((nx, ny))] = {nx: xk, ny: yk}
            self._keywords = lib
            self._keywords_built_n = len(self.examples)

    def _kw_hits(self, keywords: list[str], query_lc: str, query_tokens: set[str]) -> int:
        """Count distilled keywords present in the query: a phrase matches if it is a
        substring of the query, or all of its content tokens appear in the query."""
        hits = 0
        for kw in keywords:
            toks = [t for t in WORD_RE.findall(kw) if len(t) > 2]
            if not toks:
                continue
            if kw in query_lc or all(t in query_tokens for t in toks):
                hits += 1
        return hits

    def _keyword_gate(
        self, answer: str, neighbors: list[dict[str, str]], query: str
    ) -> tuple[str, dict[str, Any] | None]:
        """Store-corroborated keyword flip. If A and a supported rival R (support >=
        gate_min_support and >= support(A)) form a mined pair, flip A->R iff the query
        matches >= kw_margin more of R's distilled keywords than A's while matching
        <= kw_cap of A's. Defers to the strongest such rival; else keeps A."""
        if not neighbors or not self._keywords:
            return answer, None
        a = self._norm(answer)
        cnt = Counter(self._norm(n["target"]) for n in neighbors)
        sup_a = cnt.get(a, 0)
        query_lc = query.lower()
        query_tokens = set(WORD_RE.findall(query_lc))
        best_rival = None
        best_key: tuple[int, int] | None = None
        best_hits: tuple[int, int] = (0, 0)
        seen: set[str] = set()
        for n in neighbors:  # nearest-first
            r = self._norm(n["target"])
            if r == a or r in seen:
                continue
            seen.add(r)
            if cnt[r] < self.gate_min_support or cnt[r] < sup_a:
                continue
            kws = self._keywords.get(frozenset((a, r)))
            if not kws:
                continue
            hits_a = self._kw_hits(kws.get(a, []), query_lc, query_tokens)
            hits_r = self._kw_hits(kws.get(r, []), query_lc, query_tokens)
            if hits_a <= self.kw_cap and (hits_r - hits_a) >= self.kw_margin:
                key = (hits_r - hits_a, cnt[r])
                if best_rival is None or key > best_key:
                    best_rival = r
                    best_key = key
                    best_hits = (hits_a, hits_r)
        if best_rival is None:
            return answer, None
        flipped = self._label_norm.get(best_rival, best_rival)
        return flipped, {
            "from": answer,
            "to": flipped,
            "rival_support": cnt[best_rival],
            "answer_support": sup_a,
            "hits_a": best_hits[0],
            "hits_r": best_hits[1],
        }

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
        # Distil the keyword library once, on the first prediction (the store is
        # complete by then in offline mode). Cheap: <= max_pairs LLM calls total.
        if self._keywords_built_n != len(self.examples) and self.examples:
            self._build_keywords()
        neighbors, sims = self._retrieve(input)
        gate_info: dict[str, Any] | None = None
        kw_info: dict[str, Any] | None = None
        if self._is_reliable(neighbors, sims):
            # Reliable neighbourhood -> frontier path (demos + corroboration commit).
            prompt = PROMPT_TEMPLATE.format(
                examples_section=self._format(neighbors), input=input
            )
            response = self.call_llm(prompt)
            raw = extract_json_field(response, "final_answer")
            final, mode = self._resolve(raw, neighbors)
            route = "demos"
            # --- discriminative-vocabulary commit gate (the frontier's log-odds gate)
            # Only when the frontier produced a genuine on-manifold model answer
            # ("model"); leave hedge/veto/fallback repairs to the trusted commit layer.
            if mode == "model":
                flipped, gate_info = self._profile_gate(final, neighbors, input)
                if gate_info is not None:
                    final = flipped
                    mode = "profile-flip"
                else:
                    # --- distilled-keyword commit gate (the new mechanism) ---------
                    # Additive: only fires where the log-odds gate did NOT, and only
                    # toward a store-corroborated rival of a mined confusable pair.
                    flipped, kw_info = self._keyword_gate(final, neighbors, input)
                    if kw_info is not None:
                        final = flipped
                        mode = "keyword-flip"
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
            "profile_gate": gate_info,
            "keyword_gate": kw_info,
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
        self._profile_cache = {}
        self._profile_n = -1
        self._keywords = {}
        self._keywords_built_n = -1
