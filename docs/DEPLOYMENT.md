# Deployment

GitHub Pages is the sole intended hosting target. The reviewed trained-model site is prepared from experiment run 48850267144 and exact SHA-256 values. The publication workflow stages HTML, CSS, JavaScript, the verified JSON model, aggregate numerical reports and software/dataset notices; it excludes raw images, original notebook and Keras checkpoint from the website.

The workflow repeats quality checks, validates the artifact, verifies the staged site on Chromium, and uses GitHub's official Pages actions. Pages must be enabled with GitHub Actions as the source in repository settings; the workflow does not override account permissions or create a site with an unauthorized token. The public URL is only claimed after a successful deploy and live browser check.

The interface retains noindex until publication readiness and indexing are confirmed. Native CodeQL and secret-scanning alerts, repository metadata and final release review are separate. See [verified experiment](EXPERIMENT-RESULTS.md).
