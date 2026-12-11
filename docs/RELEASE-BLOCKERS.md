# Release gates

The source repository contains independently developed software, a new notebook and a static interface. The original supplied notebook is not cleared for redistribution. The dataset has a separate upstream MIT license and notice.

Before releasing the full trained-model project:
- Complete the versioned training request and inspect histories, validation controls and independent held-out metrics.
- Verify the checkpoint hash, export provenance and trained-weight parity; inspect artifacts and their licensing.
- Complete all latest quality workflows, review dependency proposals and confirm the remaining branch state.
- Verify the actual GitHub Pages deployment and browser behavior at the deployed URL.
- Confirm repository settings, metadata and native security alert status.
- Inspect tag/source contents and publish an accurately scoped release.

A static interface without bundled weights is a narrower deliverable. Do not describe a prepared workflow or local smoke test as a deployed, trained product. No stable release has been created.

## Verified milestones and scope

Full experiments, checkpoint/export parity, 17 regression tests, 99 local links, dependency audit and staged/live Chromium tests passed in publication run 48852334028. A draft research candidate has been created. Native alert inspection, complete manual accessibility assessment and metadata configuration remain outstanding. The original notebook is outside the candidate scope and must not be redistributed without permission. The candidate is not a stable production release.
