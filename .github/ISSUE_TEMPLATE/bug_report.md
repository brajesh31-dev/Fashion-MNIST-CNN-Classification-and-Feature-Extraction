---
name: Bug report
about: Report reproducible research or browser defects
labels: bug
---

## Affected surface

Choose the closest area: training, evaluation, export/parity, browser inference, browser accessibility, or documentation. For suspected vulnerabilities, follow the repository's Security policy rather than posting details publicly.

## Source and environment

- Git commit, release tag or Pages URL:
- Python and TensorFlow versions, or browser and OS:
- CPU/GPU if relevant:
- Training seed and normalization variant, or browser input mode:
- Public Actions run or artifact link if relevant:

## Steps and expected result

Start with the smallest safe reproduction. For non-browser work, give the command and needed synthetic inputs. For a browser problem, name the control, keyboard or pointer steps, viewport if relevant, and whether it occurs on the live site or a local build.

## Actual result

Quote the short, redacted error or describe the visible result. For a score or parity discrepancy, identify the class order, expected checkpoint/export hash if known, and which data split or synthetic sample you used. State whether it reproduces from a clean run directory.

## Evidence and privacy

Use synthetic fixtures. Do not attach private images, model checkpoints, secrets, raw training logs or unapproved dataset exports. Public artifact links and the smallest safe example are preferable.
