# Scientist Constraints

Future methods must preserve the benchmark interface and output format used by
`scripts/evaluate.sh`. The primary target size is 24 x 24 pixels, and the core
compressed representation uses k = 6, i.e. 4 x 4 encoded input pixels.

## Data

Use the EMNIST Letters split loaded by `data/emnist_idx.py`, resized to 24 x 24
pixels with the same preprocessing. The test subset used for scoring must not be
used for training or validation. The grating patterns in `data/emnist_idx.py`
are evaluation-only external-generalization probes.

## Compression And Depth

The evaluated artifacts must contain multi-depth predictions with shape
`N x D x 1 x 24 x 24`, where `D >= 2`. Increasing the encoded pixel count,
evaluating at only one depth, or writing the target image directly as the output
invalidates comparison with the reported scores.

## Resource Scaling

Larger training splits, longer training, higher internal spatial resolution, and
stronger implementations of the same compressed multi-depth projection problem
are allowed. Extra labeled datasets, pretrained image generators, or external
test-set supervision are not allowed for the reported benchmark scores.

## Compliance Checklist

- [ ] Uses the provided EMNIST Letters loader and preprocessing.
- [ ] Does not train on the scored test subset or grating probes.
- [ ] Keeps the k = 6 encoded input size for the core experiment.
- [ ] Produces at least two output depth planes.
- [ ] Scores only saved method artifacts through `scripts/evaluate.sh`.
