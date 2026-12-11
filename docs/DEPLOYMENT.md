# Deployment

GitHub Pages is the sole intended hosting target. The reviewed trained-model site is prepared from experiment run 48850267144 and exact SHA-256 values. The publication workflow stages HTML, CSS, JavaScript, the verified JSON model, aggregate numerical reports and software/dataset notices; it excludes raw images, original notebook and Keras checkpoint from the website.

The workflow repeats quality checks, validates the artifact, verifies the staged site on Chromium, and uses GitHub's official Pages actions. Pages must be enabled with GitHub Actions as the source in repository settings; the workflow does not override account permissions or create a site with an unauthorized token. The public URL is only claimed after a successful deploy and live browser check.

Both source previews and the hosted preview retain `noindex`. The deployed `robots.txt` disallows crawling; the deployment does not publish an indexable sitemap. Native CodeQL and secret-scanning alerts, repository metadata and final release review are separate. See [verified experiment](EXPERIMENT-RESULTS.md).

## Verified deployment

[Live FashionVision site](https://brajesh31-dev.github.io/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/). Publication run [48852334028](https://github.com/brajesh31-dev/Fashion-MNIST-CNN-Classification-and-Feature-Extraction/actions/runs/48852334028) completed successfully at commit fdab8e56e649e9098200e15236d1ba8f6db5d2b4, including staged and live 1280×800 and 375×812 Chromium tests. The trained model hash matched and the local inference controls passed. The responsive-layout update is verified separately; the original release remains unchanged.

Future Pages rebuilds retrieve the permanent reviewed release asset v0.1.0-rc.1 and recheck the exact checkpoint/report hashes, rather than relying on expiring workflow artifacts. The draft creation step has been retired.
