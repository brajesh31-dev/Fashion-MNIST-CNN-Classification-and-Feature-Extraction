# Dataset card — Fashion-MNIST

## Source and licensing
Fashion-MNIST is published by Zalando Research at https://github.com/zalandoresearch/fashion-mnist. The upstream repository specifies MIT licensing. The original upstream copyright and permission notice must accompany redistributed dataset material. The local software MIT license does not replace that notice. No dataset binaries are bundled here.

## Composition
The official distribution contains 70,000 grayscale 28 × 28 images across ten apparel classes, with 60,000 training and 10,000 test examples. The default experiment holds out a stratified 6,000-image validation subset from the official training partition. The official test partition is reserved for final evaluation.

## Intended use and limitations
Educational image classification and reproducible preprocessing comparisons. The dataset is not a representative collection of arbitrary fashion photographs, people, cultures, retail inventories or commercial environments. Do not extrapolate its scores to those domains.

## Processing and provenance
The Keras dataset loader obtains the official partitions. The preprocessing boundary accepts uint8 pixels and divides by 255 once. The explicit double-normalization control is experimental only. Record the loader version, split seed and dataset retrieval evidence for each experiment. See data/README.md and docs/METHODOLOGY.md.

## Publication
The original uploaded notebook has separate unresolved redistribution rights. No private inputs or original notebook outputs may be included in a published artifact without clearance.
