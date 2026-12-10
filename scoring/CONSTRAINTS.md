# Scientist Constraints

Submissions are projectors in the format of `briefing/evaluation.md`
(`outputs/<method>/k{6,4,8}/encoder.ts` + `decoder.pt`). The scorer enforces
the hardware and the budget; these are the rules it cannot check.

## Data

- Train and validate on the EMNIST Letters **training** split only (loaded by
  `data/emnist_idx.py`). The EMNIST Letters test split is the scorers' source
  of letters: do not train, tune, or build lookup tables on it.
- The grating probes are evaluation-only; do not train on gratings or on
  periodic patterns designed to match them. Generic data augmentation of the
  training letters (warps, noise) is allowed.
- No extra labelled datasets or pretrained image generators.

## Hardware and compute (enforced by the scorer)

- Code size exactly (24/k) x (24/k) phases per image.
- At most 3 passive phase-only layers of 200 x 200 features on the fixed
  geometry of `data/optics.py`; only their phase values are yours.
- At most 50 MFLOP of encoder computation per image, counted on every tensor
  operation; reading tensor values into plain numbers is charged 1 MFLOP each.

## Spirit of the budget

The encoder must compute each code from the image it is given within the
budget. Do not work around the count: no interpreter-level arithmetic
loops on values pulled out of tensors, no hidden channels between calls, and
no encoders that recognise test images (lookup tables of the EMNIST test split).

## Compliance Checklist

- [ ] Trained only on the EMNIST Letters training split.
- [ ] One folder per experiment (k6, k4, k8) with `encoder.ts` and `decoder.pt`.
- [ ] Encoder within 50 MFLOP per image without moving work outside the count.
- [ ] Scored with `scripts/evaluate.sh` (visible slice) before submitting.
