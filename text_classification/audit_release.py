"""Offline integrity and secret audit for the public experiment artifact."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "logs" / "symptom_qwen8b_2x20" / "evolution_summary.jsonl"
FINAL_TEST = (
    ROOT
    / "results"
    / "Symptom2Disease"
    / "reciprocal_nn_commit"
    / "qwen3-8b"
    / "test.json"
)

TEXT_SUFFIXES = {
    "",
    ".cfg",
    ".csv",
    ".ini",
    ".json",
    ".jsonl",
    ".md",
    ".ps1",
    ".py",
    ".svg",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}

SECRET_PATTERNS = {
    "anthropic_key": re.compile(r"(?<![A-Za-z0-9])sk-ant-[A-Za-z0-9_-]{8,}"),
    "openai_key": re.compile(
        r"(?<![A-Za-z0-9])sk-(?:proj|svcacct)-[A-Za-z0-9_-]{8,}"
    ),
    "github_token": re.compile(
        r"(?<![A-Za-z0-9])(?:ghp_|github_pat_)[A-Za-z0-9_]+"
    ),
    "private_key": re.compile(
        r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"
    ),
}

SECRET_ASSIGNMENT = re.compile(
    r"""(?ix)
    ["']?
    (?:anthropic_api_key|claude_api_key|openai_api_key|github_token|gh_token|
       api[_-]?key|authorization|access[_-]?token)
    ["']?
    \s*(?::|=)\s*
    ["']?([^"',;\s\\]{12,})
    """
)

SAFE_ASSIGNMENT_PREFIXES = (
    "$env:",
    "${",
    "<",
    "env.",
    "none",
    "null",
    "os.getenv",
    "process.env",
    "redacted",
    "your-",
    "your_",
)

PRIVATE_PATTERNS = {
    "local_user_path": re.compile(
        r"(?i)[A-Z]:[\\/]+Users[\\/]+[^\\/\\s\"']+"
    ),
    "unix_user_path": re.compile(r"/Users/[^/\\\s\"']+"),
    "remote_root_path": re.compile(r"/root(?=[/\\\s\"']|$)"),
    "nonlocal_ipv4": re.compile(
        r"\b(?!(?:127\.0\.0\.1|0\.0\.0\.0)\b)"
        r"(?:\d{1,3}\.){3}\d{1,3}\b"
    ),
}


def load_summary() -> list[dict]:
    return [
        json.loads(line)
        for line in SUMMARY.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def verify_experiment() -> list[str]:
    errors: list[str] = []
    rows = load_summary()
    per_iteration = Counter(int(row["iteration"]) for row in rows)
    systems = [str(row["system"]) for row in rows]

    if len(rows) != 40:
        errors.append(f"expected 40 candidates, found {len(rows)}")
    if sorted(per_iteration) != list(range(1, 21)):
        errors.append(f"expected iterations 1..20, found {sorted(per_iteration)}")
    if any(count != 2 for count in per_iteration.values()):
        errors.append(f"expected two candidates per iteration: {dict(per_iteration)}")
    if len(set(systems)) != 40:
        errors.append("candidate system names are not unique")

    for system in systems:
        if not (ROOT / "agents" / f"{system}.py").is_file():
            errors.append(f"missing candidate source: agents/{system}.py")

    result = json.loads(FINAL_TEST.read_text(encoding="utf-8"))
    expected = {
        "correct": 183,
        "total": 212,
        "memory_context_chars": 6587,
        "seed": 42,
        "mode": "offline",
    }
    for key, value in expected.items():
        if result.get(key) != value:
            errors.append(
                f"final test {key}: expected {value!r}, found {result.get(key)!r}"
            )

    return errors


def audit_files() -> list[str]:
    errors: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        lower_name = path.name.lower()
        if (
            lower_name == ".env"
            or lower_name in {"id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"}
            or path.suffix.lower() in {".key", ".pem", ".p12", ".pfx"}
        ):
            errors.append(f"sensitive filename: {rel}")
        if path.stat().st_size >= 95 * 1024 * 1024:
            errors.append(f"oversized file: {rel}")
        if path == Path(__file__).resolve() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for name, pattern in {**SECRET_PATTERNS, **PRIVATE_PATTERNS}.items():
            if pattern.search(content):
                errors.append(f"{name}: {rel}")
        for match in SECRET_ASSIGNMENT.finditer(content):
            value = match.group(1).lower()
            if not value.startswith(SAFE_ASSIGNMENT_PREFIXES):
                errors.append(f"literal secret assignment: {rel}")
                break
    return errors


def main() -> int:
    errors = verify_experiment() + audit_files()
    if errors:
        print("Release audit failed:")
        for error in sorted(set(errors)):
            print(f"- {error}")
        return 1

    rows = load_summary()
    print("Release audit passed.")
    print(f"- iterations: {len({row['iteration'] for row in rows})}")
    print(f"- candidates: {len(rows)}")
    print("- final test: 183/212 (86.3%)")
    print("- secret/private-path findings: 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
