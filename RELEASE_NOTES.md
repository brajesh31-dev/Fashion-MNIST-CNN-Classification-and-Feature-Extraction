# FashionVision AI v0.1.0-rc.1 — release candidate

First research release candidate: verified trained model and static laboratory; not a stable production release.

## Included implementation
Corrected Fashion-MNIST preprocessing, stratified validation, reusable CNN, controlled experiment commands, evaluation and explainability tools, browser model export, fixed JavaScript CNN, static research interface, documentation and scoped MIT license.

## Historical verification
Commit 1941d933ed0e7a76009665dbd6eaf7d1a5e8ec9d passed CI (48849512879), browser verification (48849512937) and dependency audit (48849513031). Repeat checks on the actual final revision.

## Remaining gates
The completed experiment run 48850267144 produced 89.91% held-out accuracy, macro F1 0.899402 and 91.4833% peak validation accuracy. The checkpoint and browser artifact hashes match; trained numerical parity passed (maximum absolute difference 4.6266e-7). See docs/EXPERIMENT-RESULTS.md. GitHub Pages deployment and live verification succeeded in publication run 48852334028. [Live site](https://brajesh31-dev.github.io/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/). The release scope is independently developed software, the verified model and aggregate reports. Native security alert inspection, repository metadata and manual accessibility assessment remain separate tasks; no production or WCAG conformance claim is made. The original supplied notebook is excluded pending rights confirmation. Do not publish a release until the intended scope, exact commit, evidence and archive are reviewed.
