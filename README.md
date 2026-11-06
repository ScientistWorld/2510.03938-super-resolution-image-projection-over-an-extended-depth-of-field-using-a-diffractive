# Super-resolution image projection over an extended depth of field using a diffractive decoder

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.03938"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.03938-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.03938](https://arxiv.org/abs/2510.03938) |
|:---|:---|
| **Domain** | Computational imaging / diffractive optics |
| **TL;DR** | A CNN compresses target images into small phase patterns, and a |

## Summary

The paper introduces an extended-depth-of-field pixel-super-resolution image
projection system. A digital CNN compresses each target image into a small
phase-only pattern, and a passive diffractive optical decoder reconstructs a
higher-resolution intensity image over a range of propagation depths. The
reusable benchmark evaluates whether a method can reconstruct 24 x 24 EMNIST
Letters from compressed inputs while preserving quality across depth and
retaining the paper's compression constraint.

## Problem

Can a compact image representation support high-fidelity projection of a larger
image over an extended depth range?

## The paper's method

The core contribution is a jointly optimized electronic encoder and passive
diffractive optical decoder that reconstructs super-resolved images over an
extended depth of field from a compressed phase pattern.

## Key results of the paper

- The paper demonstrates approximately 16-fold space-bandwidth-product
- The main numerical setting evaluates EMNIST Letters over an extended depth of
- The leakage-free reproduction reaches `core_claim_plus` at reduced scale: the

## Run it

```bash
pip install sciworld
sw research 2510.03938 --mode innovate --agent claude-code
sw evaluate 2510.03938
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

