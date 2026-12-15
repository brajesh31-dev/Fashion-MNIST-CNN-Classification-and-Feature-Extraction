# Release gates

The [v0.1.0-rc.1 research prerelease](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/releases/tag/v0.1.0-rc.1) and the [verified browser laboratory](https://brajesh31-dev.github.io/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/) are published. The existing scope is a reviewed research candidate, **not a stable production release**. Documentation changes do not create a new checkpoint, replace a release or update the deployed model.

| Gate | Evidence needed for another publication |
| --- | --- |
| Reproducible experiment | Record source commit, training request, run IDs, histories and selected checkpoint. Separate validation control from official held-out evaluation. |
| Checkpoint and browser export | Verify the immutable checkpoint and export hashes and numerical parity. Inspect the exact archive contents in addition to metadata and log status. |
| Release candidate | Require applicable checks on the candidate commit, review security and dependency alerts, and resolve genuine issues and PRs. Preserve existing tags. |
| Browser deployment | Stage only the reviewed model and allowed site assets. Confirm the expected deployment on Pages, including load, inference, keyboard navigation and fallback behavior. |
| Scope and rights | Only distribute reviewed software and artifacts. Preserve the upstream Fashion-MNIST license separately; the original supplied notebook is outside the release scope and is not cleared for redistribution. |
| Production claims | Do not call the release stable based on a successful smoke run or a research-model benchmark. State the actual dataset, class taxonomy and out-of-distribution limitations. |

[Experiment evidence](EXPERIMENT-RESULTS.md) records the full experiment, selected checkpoint and export hashes. The [existing Pages verification](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/runs/48860887771) passed its verify, deploy and live jobs. These are historical completion records for the released scope; use fresh checks for a later candidate.

For details, see [deployment](DEPLOYMENT.md), [licensing](LICENSING.md), the [model card](../MODEL_CARD.md) and [accessibility](../ACCESSIBILITY.md). Automated browser checks do not amount to a full manual accessibility audit.
