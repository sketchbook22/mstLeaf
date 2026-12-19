#!/usr/bin/env python3
"""
Generate LLM-friendly repository index and full-context bundle for mstLeaf:
  - llm-injest.txt : Raw GitHub URL of every non-ignored file (main branch)
  - llms-full.txt  : Combined raw text bundle of key docs, source code, tests, and benchmarks
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Set

ROOT = Path(__file__).resolve().parent
RAW_BASE_URL = "https://raw.githubusercontent.com/sketchbook22/mstLeaf/refs/heads/main"
IGNORE_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv"}
IGNORE_EXTS = {".pyc", ".pyo", ".so", ".o", ".a"}
GENERATED_OUTPUTS = {"llms-full.txt", "llm-injest.txt"}

KEY_FILES: List[str] = [
    "README.md",
    "CITATION.cff",
    "ATTRIBUTIONS.md",
    "pyproject.toml",
    "Makefile",
    "mstleaf/__init__.py",
    "mstleaf/dsu_bottleneck.py",
    "mstleaf/f2.py",
    "mstleaf/matching.py",
    "mstleaf/_c_backend.py",
    "mstleaf/core.py",
    "csrc/mstleaf.c",
    "csrc/exact_tsp_bb.c",
    "csrc/large_scale_bench.c",
    "benchmarks/bench_optimal_edges.py",
    "benchmarks/bench_frontier.py",
    "benchmarks/bench_large_scale.py",
    "benchmarks/plot_pareto.py",
    "docs/JOINT_MISSES_ANALYSIS.md",
    "docs/RPAPG_2MATCH_REMAINING_MISSES.md",
    "tests/test_mstleaf.py",
]


def _git_ignored_set(paths: List[str]) -> Set[str]:
    if not paths:
        return set()
    try:
        proc = subprocess.run(
            ["git", "check-ignore", "--no-index", "--stdin"],
            cwd=ROOT,
            input="\n".join(paths) + "\n",
            capture_output=True,
            text=True,
            check=False,
        )
        return {ln.strip() for ln in proc.stdout.splitlines() if ln.strip()}
    except OSError:
        return set()


def main() -> None:
    cand_files: List[str] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part in IGNORE_DIRS for part in rel.parts) or path.suffix in IGNORE_EXTS:
            continue
        rel_str = rel.as_posix()
        if rel_str in GENERATED_OUTPUTS:
            continue
        cand_files.append(rel_str)

    ignored = _git_ignored_set(cand_files + KEY_FILES)
    files = [f for f in cand_files if f not in ignored]

    (ROOT / "llm-injest.txt").write_text(
        "\n".join(f"{RAW_BASE_URL}/{rel}" for rel in files) + "\n",
        encoding="utf-8",
    )

    sections = [
        "# mstLeaf — Full LLM Context Bundle",
        "# Repository: https://github.com/sketchbook22/mstLeaf",
        f"# Raw Base URL: {RAW_BASE_URL}",
        "",
    ]
    included_key = 0
    for rel_str in KEY_FILES:
        if rel_str in ignored:
            continue
        fpath = ROOT / rel_str
        if not fpath.is_file():
            continue
        included_key += 1
        sections.extend([
            "=" * 80,
            f"FILE: {rel_str}",
            f"RAW_URL: {RAW_BASE_URL}/{rel_str}",
            "=" * 80,
            fpath.read_text(encoding="utf-8", errors="replace").rstrip(),
            "",
        ])
    (ROOT / "llms-full.txt").write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(f"Wrote llm-injest.txt ({len(files)} URLs) and llms-full.txt ({included_key} files)")


if __name__ == "__main__":
    main()
