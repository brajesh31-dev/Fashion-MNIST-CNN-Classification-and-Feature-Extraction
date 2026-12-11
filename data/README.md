# Fashion-MNIST dataset

Fashion-MNIST is provided by Zalando Research: https://github.com/zalandoresearch/fashion-mnist. The upstream dataset repository specifies MIT licensing; preserve its copyright and permission notice when redistributing material from it. The repository's own MIT license does not replace the upstream notice.

The official partitions contain 60,000 training and 10,000 test grayscale images, with ten clothing categories and 28 × 28 pixels per image. Keras downloads these inputs during local training. No dataset files are bundled.

The default stratified split reserves 10% of the training partition for validation (54,000 training and 6,000 validation). The official test data are not passed to the training loop. The input contract is uint8, with one conversion to float32 and division by 255. The explicit double-normalization option is a negative control, not the production preprocessing method.

The uploaded source notebook has no accompanying license and is excluded pending confirmation of redistribution rights.
