# Branch and history audit

Audit date: 2026-08-16

## Repository mapping

| State | Repository URL | Name |
| --- | --- | --- |
| Original public repository | `https://github.com/MachineLearning-Nerd/icml26-repro-Mzdg78Zg7l-attention-fisher-geometry` | `icml26-repro-Mzdg78Zg7l-attention-fisher-geometry` |
| Final public repository | `https://github.com/MachineLearning-Nerd/icml26-attention-fisher-geometry` | `icml26-attention-fisher-geometry` |

The final name follows the collection convention: `icml26-` plus a concise
paper name. No paper identifier is put in the final slug because the title is
already distinctive.

## Original remote state

The original repository had one public branch:

| Branch | Original tip | Notes |
| --- | --- | --- |
| `master` | `aa80311f410013a14e2ec57d87959eb1397bfbaa` | Default and only branch; no `main` or `orx/*` branch was present |

The original reachable history contained two commits:

| Original commit | Author and committer | Message |
| --- | --- | --- |
| `aa80311f410013a14e2ec57d87959eb1397bfbaa` | Dinesh Jinjala `<jinjaladinesh@gmail.com>` | `Remove local artifact paths before publication` |
| `0993b06b3892ce671659dc11b97c63cc21f231c2` | Dinesh Jinjala `<jinjaladinesh@gmail.com>` | `Reproduce Attention Implements the Fisher Geometry of Exponential Families (ICML 2026, Mzdg78Zg7l)` |

## Final branch policy

- `main` is the only public release branch and the GitHub default branch.
- The legacy `master` branch is removed after the rename; no `orx/*` branch is
  retained.
- Every reachable final commit uses
  `MachineLearning-Nerd <MachineLearning-Nerd@users.noreply.github.com>` as
  both author and committer.
- This history normalization does not turn the clean-room implementation into
  official paper code; paper provenance remains the ICML/OpenReview record.

The final branch list, remote URL, commit identities, required documents, and
evidence thresholds are checked by [`verify_final.py`](verify_final.py) and
rechecked against GitHub after publication.
