"""Contrastive Field-Guide Memory - LLM-distilled discriminative signatures.

Raw few-shot demonstrations force the model to re-derive, on every query, what makes
each category distinct. This system instead uses the LLM at LEARNING time to distil a
compact "field guide": for every category it writes a one-line signature naming that
category's hallmark features AND how it differs from the category it is most often
confused with (found generically via TF-IDF centroid similarity - no dataset
knowledge). At inference the model sees the full field guide (every category, so
recall is never capped) plus a few nearest raw cases for grounding, and reasons over
the distilled discriminative rules rather than over redundant raw text.

Novel mechanism vs base: the LEARNING STRATEGY (LLM-distilled contrastive signatures
instead of raw example storage) and the MEMORY CONTENT (natural-language rules keyed
by category, built once, lazily, on the first prediction).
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

PROMPT_TEMPLATE = """You are classifying the problem below into exactly one category.

Use the FIELD GUIDE as your primary reference - it lists each category's hallmark \
features and how it differs from the category it is most often confused with. Use the \
RETRIEVED CASES only as concrete grounding.

**Field guide (all categories):**
{guide}

**Most similar past cases:**
{cases}

**Problem:**
{input}

**Instructions:**
- Match the problem's specific details to the single best field-guide entry.
- When categories look alike, rely on the distinguishing features noted in the guide.
- Think briefly, then commit to one answer.
- "final_answer" must be the exact category name, nothing else.

{{"reasoning": "[which features decide it]", "final_answer": "[your answer]"}}"""

DISTILL_PROMPT = """You are compiling a concise reference guide for a classification task.

Category to summarise: "{label}"
Most easily confused with: "{neighbor}"

Sample cases of "{label}":
{pos}

Sample cases of the look-alike "{neighbor}":
{neg}

Write ONE line (at most 30 words) stating the hallmark features that identify \
"{label}" and the key features that distinguish it from "{neighbor}". Keep it general \
enough to apply to new cases.

Respond in JSON: {{"signature": "[one line]"}}"""

MAX_CHARS = 30000
DISTILL_EX_CHARS = 280  # per-example truncation inside a distillation prompt
TOKEN_RE = re.compile(r"[a-z0-9]+")


class ContrastiveFieldGuide(MemorySystem):
    """Memory that distils per-category contrastive signatures with the LLM."""

    def __init__(
        self,
        llm: LLMCallable,
        num_cases: int = 4,
        max_distill: int = 3,
    ):
        super().__init__(llm)
        self.num_cases = num_cases  # nearest raw cases shown for grounding
        self.max_distill = max_distill  # examples per class fed to the distiller
        self.examples: list[dict[str, str]] = []
        # Retrieval index (rebuilt lazily when the example set changes).
        self._lock = threading.Lock()
        self._index_n = -1
        self._vocab: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._mat: np.ndarray | None = None
        # Field guide (built lazily on first prediction; rebuilt if pool grows).
        self._build_lock = threading.Lock()
        self._built_n = -1  # #examples the guide was last built from
        self._sigs: dict[str, str] = {}
        self._guide = ""
        self._pre = ""  # common prefix shared by all stored inputs (boilerplate)
        self._suf = ""  # common suffix shared by all stored inputs (boilerplate)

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

    def _retrieve(self, query: str) -> list[dict[str, str]]:
        if not self.examples:
            return []
        self._ensure_index()
        sims = self._mat @ self._vectorize(query)
        order = np.argsort(-sims)[: self.num_cases]
        return [self.examples[int(i)] for i in order]

    def _format(self, cases: list[dict[str, str]]) -> str:
        parts, total = [], 0
        for ex in cases:
            gist = self._gist(ex.get("raw_question", ex["input"]))
            part = f"- [{ex['target']}] {gist}"
            if total + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total += len(part) + 1
        return "\n".join(parts)

    # --- boilerplate-stripping "gist" (general, not dataset-specific) --------
    def _compute_common_affixes(self) -> None:
        ins = [e["input"] for e in self.examples]
        if len(ins) < 2:
            self._pre = self._suf = ""
            return
        pre = ins[0]
        for s in ins[1:]:
            m = 0
            for a, b in zip(pre, s):
                if a != b:
                    break
                m += 1
            pre = pre[:m]
            if not pre:
                break
        suf = ins[0]
        for s in ins[1:]:
            m = 0
            for a, b in zip(reversed(suf), reversed(s)):
                if a != b:
                    break
                m += 1
            suf = suf[len(suf) - m :] if m else ""
            if not suf:
                break
        self._pre, self._suf = pre, suf

    def _gist(self, text: str) -> str:
        g = text
        if self._pre and g.startswith(self._pre):
            g = g[len(self._pre) :]
        if self._suf and g.endswith(self._suf):
            g = g[: len(g) - len(self._suf)]
        g = g.strip()
        return g or text.strip()

    # --- LLM-distilled contrastive field guide -------------------------------
    def _examples_block(self, idxs: list[int]) -> str:
        lines = []
        for i in idxs[: self.max_distill]:
            lines.append(f"- {self._gist(self.examples[i]['input'])[:DISTILL_EX_CHARS]}")
        return "\n".join(lines) if lines else "(none)"

    def _distill_class(
        self, label: str, neighbor: str, by_class: dict[str, list[int]]
    ) -> str:
        prompt = DISTILL_PROMPT.format(
            label=label,
            neighbor=neighbor or "other categories",
            pos=self._examples_block(by_class[label]),
            neg=self._examples_block(by_class.get(neighbor, [])),
        )
        try:
            sig = extract_json_field(self.call_llm(prompt), "signature").strip()
        except Exception:
            sig = ""
        if not sig:  # graceful fallback to a representative raw gist
            sig = self._gist(self.examples[by_class[label][0]]["input"])[:DISTILL_EX_CHARS]
        return re.sub(r"\s+", " ", sig)

    def _ensure_guide(self) -> None:
        if self._built_n == len(self.examples):
            return
        with self._build_lock:
            if self._built_n == len(self.examples) or not self.examples:
                return
            self._ensure_index()
            self._compute_common_affixes()
            by_class: dict[str, list[int]] = defaultdict(list)
            for i, ex in enumerate(self.examples):
                by_class[ex["target"]].append(i)
            classes = sorted(by_class)
            # Nearest confusable class per class, via TF-IDF centroid similarity.
            cents = []
            for lab in classes:
                c = self._mat[by_class[lab]].mean(axis=0)
                nrm = np.linalg.norm(c)
                cents.append(c / nrm if nrm > 0 else c)
            cmat = np.array(cents, dtype=np.float32)
            csim = cmat @ cmat.T
            np.fill_diagonal(csim, -1.0)
            sigs = {}
            for ci, lab in enumerate(classes):
                nb = classes[int(np.argmax(csim[ci]))] if len(classes) > 1 else ""
                sigs[lab] = self._distill_class(lab, nb, by_class)
            self._sigs = sigs
            self._guide = "\n".join(f"- {lab}: {sigs[lab]}" for lab in classes)
            self._built_n = len(self.examples)

    # --- MemorySystem API ----------------------------------------------------
    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self._ensure_guide()
        cases = self._retrieve(input)
        prompt = PROMPT_TEMPLATE.format(
            guide=self._guide or "(no reference categories learned yet)",
            cases=self._format(cases) or "(no comparable cases yet)",
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_cases": len(cases),
            "num_signatures": len(self._sigs),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        # Index is rebuilt lazily on next predict (count mismatch triggers it).

    def get_context_length(self) -> int:
        if not self.examples or self._built_n != len(self.examples):
            return len(self._guide)
        self._ensure_index()
        cases = [self.examples[i] for i in range(min(self.num_cases, len(self.examples)))]
        return len(self._guide) + len(self._format(cases))

    def get_state(self) -> str:
        return json.dumps(
            {
                "examples": self.examples,
                "num_cases": self.num_cases,
                "max_distill": self.max_distill,
                "signatures": self._sigs,
            },
            indent=2,
        )

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self.num_cases = data.get("num_cases", self.num_cases)
        self.max_distill = data.get("max_distill", self.max_distill)
        self._sigs = data.get("signatures", {}) or {}
        self._mat = None
        self._index_n = -1
        # If signatures were persisted, restore the guide and skip the rebuild.
        if self._sigs:
            self._compute_common_affixes()
            self._guide = "\n".join(
                f"- {lab}: {self._sigs[lab]}" for lab in sorted(self._sigs)
            )
            self._built_n = len(self.examples)
        else:
            self._built_n = -1
            self._guide = ""
