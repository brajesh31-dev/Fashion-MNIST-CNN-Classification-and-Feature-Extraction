# Deployment

GitHub Pages is the sole intended hosting target. Enable GitHub Actions as the Pages source in repository settings. The prepared Publish FashionVision static laboratory workflow requires an explicit confirm_scope input on main.

The job repeats Python and numerical parity checks, dependency auditing and desktop/mobile Chromium verification. It copies only index.html, styles.css, app.js and cnn.js to the deployment artifact, together with robots.txt. No dataset, original notebook, experiment files or trained weights are included. The interface retains noindex metadata and requires a user-supplied compatible model.

After deployment, verify the actual Pages URL, asset loading, browser console, image preprocessing and model validation in desktop and mobile viewports. Check the project subpath rather than assuming root hosting. Do not publish a bundled model until trained checkpoint evaluation, parity, artifact rights and provenance are verified.

The workflow is prepared, not dispatched. Neither live hosting nor a full model release has been verified.
