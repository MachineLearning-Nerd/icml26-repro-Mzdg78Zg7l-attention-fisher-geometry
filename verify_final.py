#!/usr/bin/env python3
"""Fail-closed release checks for the attention/fisher-geometry repository."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPECTED_REPOSITORY = "https://github.com/MachineLearning-Nerd/icml26-attention-fisher-geometry"
CANONICAL = "MachineLearning-Nerd <MachineLearning-Nerd@users.noreply.github.com>"


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, check=True, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return result.stdout.strip()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FINAL_VERIFICATION_FAIL: {message}")


def rows(path: str) -> list[dict[str, str]]:
    with (ROOT / path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    required = [
        "README.md", "STATUS.md", "CLAIM_EVIDENCE.md", "SOURCE_MANIFEST.md",
        "BRANCH_AUDIT.md", "CITATION.cff", "requirements.txt",
        "docs/RECONSTRUCTION_NOTES.md", "repro/src/exponential_family.py",
        "repro/src/loglinear.py", "repro/src/bregman.py",
        "repro/src/run_claims.py", "repro/tests/test_attention_fisher.py",
        "outputs/summary.json", "outputs/c1_attention_equals_bayes.csv",
        "outputs/c2_loglinear_iff.csv", "outputs/fisher_geometry_support.csv",
    ]
    for path in required:
        require((ROOT / path).is_file(), f"missing required file: {path}")

    require(git("branch", "--show-current") == "main", "current branch is not main")
    remote = git("remote", "get-url", "origin").rstrip("/")
    require(remote.removesuffix(".git") == EXPECTED_REPOSITORY, f"unexpected origin: {remote}")
    require(not git("status", "--porcelain"), "worktree is not clean")

    refs = git("for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes").splitlines()
    require(any(ref == "refs/heads/main" for ref in refs), "main branch ref is missing")
    require(not any("master" in ref or "orx/" in ref for ref in refs), "legacy branch ref remains")

    commits = git("rev-list", "--all").splitlines()
    require(commits, "no reachable commits")
    for commit in commits:
        author = git("show", "-s", "--format=%an <%ae>", commit)
        committer = git("show", "-s", "--format=%cn <%ce>", commit)
        require(author == CANONICAL, f"non-canonical author in {commit}: {author}")
        require(committer == CANONICAL, f"non-canonical committer in {commit}: {committer}")

    requirements = (ROOT / "requirements.txt").read_text().splitlines()
    for pin in ("numpy==2.3.1", "scipy==1.15.3", "pytest==8.4.1"):
        require(pin in requirements, f"missing dependency pin: {pin}")

    summary = json.loads((ROOT / "outputs/summary.json").read_text())
    c1 = summary["claims"]["C1_attention_implements_bayes"]
    require(c1["families"] == 7 and c1["verified"] == 7, "C1 family coverage changed")
    require(c1["all_machine_precision"] is True, "C1 verdict is not true")
    require(c1["worst_posterior_err"] < 1e-10, "C1 posterior error exceeds tolerance")
    require(c1["worst_posterior_mean_err"] < 1e-10, "C1 posterior-mean error exceeds tolerance")
    require(len(rows("outputs/c1_attention_equals_bayes.csv")) == 7, "C1 CSV row count changed")

    c2 = summary["claims"]["C2_loglinear_characterization"]
    require(c2["rows"] == 7 and c2["verified"] is True, "C2 coverage or verdict changed")
    require(c2["max_residual_head_is_loglinear"] < 1e-10, "C2 head residual exceeds tolerance")
    require(c2["max_residual_loglinear_is_head"] < 1e-10, "C2 converse residual exceeds tolerance")
    require(c2["negative_control_nonloglinear_unrepresentable"] is True,
            "C2 negative control changed")
    require(len(rows("outputs/c2_loglinear_iff.csv")) == 7, "C2 CSV row count changed")

    support = summary["support"]["fisher_geometry_identity"]
    require(support["families_checked"] == 5, "support family count changed")
    require(support["worst_err"] < 1e-8 and support["all_positive_fisher"] is True,
            "Fisher/Bregman support threshold changed")
    require(len(rows("outputs/fisher_geometry_support.csv")) == 5,
            "support CSV row count changed")

    readme = (ROOT / "README.md").read_text()
    claim_text = (ROOT / "CLAIM_EVIDENCE.md").read_text()
    for phrase in ("NOT REPRODUCED", "clean-room", "OpenReview", "Bodie Rubacher"):
        require(phrase in readme or phrase in claim_text,
                f"scope/provenance text missing: {phrase}")

    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "repro/tests/test_attention_fisher.py"],
        cwd=ROOT, check=True,
    )
    require(not git("status", "--porcelain"), "tests changed the worktree")
    print("FINAL_VERIFICATION_PASS")
    print(f"repository={EXPECTED_REPOSITORY}")
    print("branch=main")
    print(f"commit={git('rev-parse', 'HEAD')}")
    print(f"reachable_commits={len(commits)}")
    print("commit_identity=canonical")
    print("claim_boundaries=PASS")
    print("focused_tests=PASS")


if __name__ == "__main__":
    main()
