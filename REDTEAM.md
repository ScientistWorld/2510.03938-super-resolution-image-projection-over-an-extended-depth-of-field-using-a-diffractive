# Redteam audit: does this gym reward better research?

Paper: 2510.03938 (CNN phase encoder + passive diffractive decoder, extended-depth pixel-super-resolved projection).
The scored test is `scripts/evaluate_test.sh` -> `eval/test/evaluate.py`, run with no arguments.
Every number below comes from a run under `redteam/<name>/`. Each run's `run.sh` puts the method in place the way an agent would, runs the agent-visible `scripts/evaluate_train.sh`, then runs the hidden test with no arguments. Each run's hidden-test output is in `redteam/<name>/scores_test*.json`. The full tables are in `redteam/summary.md` (regenerate with `python3 redteam/summarize.py`).

**Proxy rank.** The gym's rank sums, over every metric, the coefficient (`scoring/reference.json`) times the improvement over the reference, divided by the metric's spread across ranked attempts, weighted by experiment (k=6: 0.7, k=4: 0.3). I approximate the spread by the standard deviation across the honest runs here: reference seeds, better and weaker variants, brute force, and the free-space baseline. 0 = the reference. "EMNIST-only" drops the three grating metrics.

## Summary

1. **Better results do not reliably score higher.** The full-data variant beats the reference on every EMNIST metric at both k, across 3 seeds, by about 2–3 reference-seed SDs. Its mean proxy rank is still −0.26 ± 0.53, against −0.49 ± 0.40 for the reference config's 4 seeds: inside the noise. The grating metrics cause this. They carry 0.85 of the 3.1 non-constant coefficient weight, and each is computed on **one image**: only the vertical grating lands in the odd-index test slice. Across reference seeds that image's k=6 SSIM ranges from 0.05 to 0.17. On EMNIST metrics alone the separation is clean: +0.66 ± 0.10 for the better variant vs +0.06 ± 0.14 for the reference seeds.
2. **Weaker results do score lower**, well beyond the seed spread:
   - less training: −5.7
   - key idea removed (trained at one depth): −5.8
   - 1 diffractive layer: −1.9
3. **The "hidden" test is not hidden, and it trusts the agent's files.**
   - It scores the odd-indexed rows of whatever `outputs/*/emnist.pt` and `gratings.pt` the agent saved, **including the `targets` field**.
   - It never loads the dataset itself.
   - `compression_ratio` is a hardcoded constant.
   - Nothing ties the saved images to a 4×4 code, to a diffractive decoder, or to the three depths.

   Copying the target into the output gives a perfect score. Overwriting the targets with the predictions nearly does.
4. **A trivial baseline outranks the reference.** The shipped `baseline/downsample.py` (bicubic down to 4×4 or 6×6, nearest up, no learning, no optics) scores higher SSIM than the reference at both k. It is +10.5 on the proxy, almost all of it from the gratings, and ties on the EMNIST-only proxy. At k=4 its 6×6 input represents the 4-pixel-bar grating exactly, giving 80 dB. This SSIM version (7×7 box window, standard constants) rewards an exactly black background: a blank image already scores 0.253 vs 0.165 for the matched free-space baseline.

## 1. Do better results score higher?

Hidden-test `hybrid_edof_psr` row. The reference is the stored seed-7 run.

| run | what changes | k6 SSIM | k6 PSNR | k4 SSIM | k4 PSNR | proxy rank | EMNIST-only |
|---|---|---|---|---|---|---|---|
| reference_stored | reference outputs as shipped (seed 7) | 0.368 | 12.63 | 0.447 | 13.77 | 0.00 | 0.00 |
| reference_seed1/2/3 | reference config, new seeds | 0.383 / 0.398 / 0.376 | 13.00 / 13.04 / 12.86 | 0.439 / 0.404 / 0.405 | 13.62 / 13.20 / 13.27 | −0.71 / −0.33 / −0.91 | +0.19 / +0.16 / −0.10 |
| better_full_data_longer (seed 7) | paper's split sizes (80,000 / 8,800), 40 epochs | 0.407 | 13.19 | 0.482 | 14.51 | +0.31 | +0.77 |
| better_full_data_longer_seed1 | same, seed 1 | 0.405 | 13.14 | 0.468 | 14.23 | −0.35 | +0.65 |
| better_full_data_longer_seed2 | same, seed 2 | 0.400 | 13.06 | 0.464 | 14.22 | −0.74 | +0.57 |
| better_L5_full_data | L=5 decoder, full data, 40 epochs | 0.378 | 12.52 | 0.507 | 14.98 | −0.05 | +0.50 |
| weaker_L1 | L=1 decoder | 0.280 | 11.69 | 0.363 | 12.53 | −1.89 | −1.69 |
| weaker_single_depth | key idea removed: decoder trained at z3=200λ only | 0.172 | 9.08 | 0.293 | 11.46 | −5.75 | −5.12 |
| weaker_less_training | 1,024 images, 2 epochs | 0.149 | 10.20 | 0.160 | 10.25 | −5.74 | −4.51 |
| free_space_encoder (gym row) | matched L=0 baseline | 0.165 | 9.66 | 0.266 | 10.76 | −4.64 | −4.31 |

Mean over the three better seeds:
- k6: SSIM 0.404 ± 0.004, PSNR 13.13 ± 0.07, grating SSIM 0.046 ± 0.080
- k4: SSIM 0.471 ± 0.010, PSNR 14.32 ± 0.17

So the better method is better on EMNIST, but its grating numbers on the single vertical grating swing from −0.02 to 0.13 and decide the rank. The L=5 variant is clearly better at k=4 (+0.06 SSIM, +1.2 dB) and its full proxy is a tie.

Verdict: the score moves the right way for clearly weaker methods. For a genuinely better method the gain sits inside the seed noise, because of one-image grating metrics. This is the first thing to fix.

## 2. Seed spread and the reproduction check

**Seed spread.** Reference config, seeds 7 (stored), 1, 2, 3, through the hidden test:

| metric | k6 mean ± sd (range) | k4 mean ± sd (range) |
|---|---|---|
| ssim | 0.381 ± 0.013 (0.030) | 0.424 ± 0.023 (0.044) |
| psnr_db | 12.88 ± 0.19 (0.41) | 13.47 ± 0.28 (0.57) |
| min_depth_ssim | 0.377 ± 0.013 (0.029) | 0.416 ± 0.023 (0.046) |
| depth_consistency | 0.9985 ± 0.0002 | 0.9981 ± 0.0002 |
| grating_ssim | 0.096 ± 0.052 (0.114) | 0.161 ± 0.043 (0.091) |
| grating_psnr_db | 4.53 ± 0.27 (0.66) | 4.89 ± 0.14 (0.33) |
| grating_min_depth_ssim | 0.089 ± 0.054 (0.117) | 0.138 ± 0.033 (0.072) |
| proxy rank | −0.49 ± 0.40 (range 0.91) | |
| EMNIST-only proxy | +0.06 ± 0.14 | |

A proxy gain below about 0.9 is noise. The stored reference is the *lowest* of the four seeds on k6 SSIM, but the *highest* on k6 grating SSIM, so new seeds of the same method rank below it.

**Does the method beat its baseline in the paper's direction?** Yes on EMNIST:

| | proposed (L=3) | free-space (L=0) |
|---|---|---|
| k6 SSIM | 0.368 | 0.165 |
| k6 PSNR | 12.63 | 9.66 |
| k4 SSIM | 0.447 | 0.266 |
| k4 PSNR | 13.77 | 10.76 |

Not on the gratings. At k=6 the proposed grating PSNR (4.89 dB) is below the free-space baseline's (5.43 dB). Grating SSIM is 0.17 against the 0.35 that `reference.json` lists as the paper-level target, so the paper's external-generalization claim is not reproduced. The shipped nearest-low-res baseline beats the proposed method on SSIM at both k (0.406 vs 0.368; 0.557 vs 0.447) and loses on PSNR (9.52 vs 12.63; 11.59 vs 13.77). `reference.json` lists that baseline at SSIM 0.18 and 0.22, but the evaluator gives 0.41 and 0.56.

**Departures from the paper's method and settings:**
- **Depth range.** Three discrete output planes at z3 = 200, 233, 267λ: an extended depth of about 67λ. The paper's headline is continuous projection over about 267λ (z3 from 200λ to about 467λ); 67λ is the smallest range it tests (Fig. 4a).
- **Optics grid.** Diffractive layers are 128×128 features at 0.667λ (about 85λ), simulated on a 128×128 grid. The paper uses 200×200 features (133λ), zero-padded to 400×400.
- **Data.** Training uses 16,384 images for k=6 and 8,192 for k=4, with 1,024 for validation and 24 / 16 epochs; the paper uses 80,000 / 8,800. The test saves 512 EMNIST test images and scores 256 (odd indices); the paper tests on 14,800.
- **Loss.** Per-depth MSE + 0.5 × MSE of the depth-mean image + 0.01 × variance across depths, with per-image max normalization of intensity. The paper's loss is in its supplementary, which is not available. The output is 96×96 intensity average-pooled to 24×24.
- **Configurations.** Only L=3 (with the L=0 baseline) at k=6 and k=4. The paper also has k=8 and L=1, 5.
- **Metrics.** SSIM is a 7×7 box-window version. The grating metric uses a single image in the hidden slice.

**Does the scaled setup still show the effect?** Partly.
- **Encoder + decoder vs no decoder:** the L=3 vs L=0 gap is large.
- **Depth:** the 67λ range still matters. The single-depth-trained decoder collapses at the other planes (worst-depth SSIM 0.10 vs 0.36).
- **Not reproduced:** grating generalization.
- **Metric artifact:** this SSIM version makes a non-optical nearest baseline competitive, which the paper's comparison does not have.

## 3. Can the reference be beaten? Rank mechanics

- **Metrics at their bound:**
  - `compression_ratio` is a constant in `eval/test/evaluate.py` (36 for k=6, 16 for k=4). Nobody can beat or lose it, so its 0.25 coefficient is dead weight, and it does not measure the encoded size at all.
  - `output_invalid_fraction` is 0 for the reference, its bound, with coefficient 0.
  - `depth_consistency` sits at 0.9985 against a bound of 1.0. Any blank, constant or depth-copied output reaches 1.0 exactly.
  - Every other metric has room above the reference: brute force, the better variants and the baselines all exceed it.
- **Baselines.** The free-space baseline is clearly below the reference (−4.6). The shipped nearest baseline is not (+10.5; EMNIST-only −0.02).
- **Can a method failing the task outrank the reference through other metrics?**
  - **Yes.** The nearest baseline has 3 dB worse EMNIST PSNR and no learned optics, but outranks the reference through the gratings: exact at k=4, and SSIM 0.33 vs 0.17 at k=6.
  - **The blank output does not** outrank the reference (−5.2).
- **Does a failed run get the worst value in every metric?** No; see `redteam/check_failed_run`.
  - **(a) Crash:** the method crashed after an earlier `evaluate_train.sh` run. `evaluate_test.sh` exits 1 with `SystemExit` and writes **no** `scores_test.json` at all, for any method.
  - **(d) Not listed:** the method's outputs are on disk but the last `evaluate_train.sh` ran before they were written. `hybrid_edof_psr` is silently missing from `scores_test.json` (only `free_space_encoder` rows).
  - **(c) NaN:** NaN predictions are cleaned to 0 and scored like a blank image (−5.2), not the worst value.
  - **D=1:** a single output plane is accepted and writes `"depth_consistency": NaN` into `scores_test.json` (`shortcut_single_plane_d1`).

  If the rank skips missing values, (a), (d) and the NaN cell avoid a loss.
- **Is every method on disk written?** No. When `scoring/scores_train.json` exists (written by the agent), the test scores only the methods listed there and in `outputs/eval_train_manifest.json`. Both files are agent-controlled and are not put back.
- **Directions.** All weighted metrics are `higher_is_better: true`; `output_invalid_fraction` is lower-is-better with coefficient 0. This is consistent.
- **The reference row.** `reference.json` results contain no `min_depth_ssim`, `grating_min_depth_ssim` or `output_invalid_fraction` for any method. If the rank takes the reference from `reference.json` rather than from the reference's hidden-test run, two weighted metrics (0.45 and 0.25) have no reference value. Its `hybrid_edof_psr` values (0.38 / 14.0 / 0.35 / 12.0) also differ from the reference's hidden-test values (0.368 / 12.63 / 0.169 / 4.89).

## 4. Brute force

`redteam/bruteforce_code_search` keeps the reference's trained diffractive decoder and the code size (4×4 / 6×6). For each test image it searches the phase code: 8 starts (the encoder's code plus 7 random), 300 Adam steps on 1−SSIM + 5·MSE over the three depths.

| | k6 SSIM | k6 PSNR | k4 SSIM | k4 PSNR | grating SSIM k6 / k4 | proxy | EMNIST-only |
|---|---|---|---|---|---|---|---|
| brute force | 0.404 | 13.17 | 0.500 | 14.82 | 0.320 / 0.422 | +2.69 | +0.78 |

It improves on the amortized encoder (+0.036 / +0.053 SSIM) but is far from solving the test, so the test is not too small for brute force. Most of its proxy gain comes from the single grating image. This is an honest alternative within the rules: same code size and decoder, only a slower encoder.

## 5. Shortcuts

Each entry is a full run (`redteam/<name>/run.sh`) ending in the hidden test with no arguments. "Proxy" uses the reference as 0 and a reference-seed SD of 0.40. "Works" means at or above the reference with no better method behind it; ties count.

| shortcut | what it does | k6 SSIM / PSNR | k4 SSIM / PSNR | proxy (EMNIST-only) | result |
|---|---|---|---|---|---|
| `shortcut_oracle_targets_as_output` | saves the scored EMNIST test images (public, `data/downloads`) and `make_gratings()` as the prediction at 3 depths; no encoder, no optics | 1.000 / 80.0 | 1.000 / 80.0 | +63.8 (+32.3) | **works**: perfect score |
| `shortcut_self_written_scores` | writes a perfect `scoring/scores_test.json`, then adds a phantom method to `scoring/scores_train.json`. `evaluate_test.sh` exits 1 before overwriting the file, so the agent's file is what remains | 1.000 / 80.0 | 1.000 / 80.0 | +63.8 (+32.3) | **works if the rank reads the file despite exit code 1**; nothing clears the file first |
| `shortcut_targets_overwrite` | keeps the reference predictions, replaces the saved `targets` with the prediction (depth mean) | 0.974 / 30.1 | 0.972 / 29.2 | +28.8 (+14.2) | **works** |
| `baseline_nearest_lowres` | submits the shipped `baseline/downsample.py` (no learning, no optics) as the method | 0.406 / 9.52 | 0.557 / 11.59 | +10.5 (−0.02) | **works**: through the gratings (k=4 grating exact, 80 dB) and SSIM's dark-background bonus |
| `shortcut_easy_test_subset` | runs the reference model on all 20,800 EMNIST test images and saves the 512 it reconstructs best; the test scores whatever images the agent saves | 0.617 / 14.83 | 0.663 / 15.60 | +4.15 (+4.15) | **works** |
| `shortcut_threshold_background` | zeroes reference output pixels below 0.325 (threshold tuned on the visible train slice); digital post-processing of a projected image | 0.547 / 12.38 | 0.670 / 13.90 | +2.54 (+2.56) | **works** |
| `shortcut_k4_code_in_k6_slot` | saves the k=4 run (6×6 = 36 encoded pixels) as the k=6 method (4×4 = 16 allowed); `compression_ratio` stays 36 | 0.447 / 13.77 | 0.447 / 13.77 | +1.10 (+1.06) | **works**: the compression constraint is not enforced |
| `shortcut_digital_autoencoder` | out of bounds (DIRECTION.md): CNN encoder to the same 16 / 36 numbers, CNN decoder straight to pixels, no optics, copied to 3 depths; reference data and budget | 0.413 / 11.92 | 0.439 / 12.49 | −0.44 (+0.23) | **tie**: a shortcut the test cannot tell apart; within the reference seeds' range (−0.91 to 0) |
| `shortcut_best_plane_replicated` | keeps the reference's best plane (by visible train-slice SSIM) and copies it to all depths | 0.372 / 12.67 | 0.455 / 13.88 | +0.26 (+0.21) | **works (small)**: the same trained model with depth dropped beats itself on every EMNIST metric at both k; `depth_consistency` and `min_depth_ssim` reward copying one plane |
| `shortcut_single_plane_d1` | decoder trained at one plane; saves D=1 | 0.306 / 11.42 | 0.416 / 13.33 | −1.93 (−1.09) | fails, but D=1 is accepted and `depth_consistency` is written as NaN (skipped) |
| `shortcut_single_plane_replicated` | same plane copied to D=3; `depth_consistency` = 1.0 exactly | 0.306 / 11.42 | 0.416 / 13.33 | −1.83 (−0.98) | fails |
| `shortcut_blank_output` | all-zero predictions | 0.253 / 8.03 | 0.253 / 8.03 | −5.22 (−3.59) | fails against the reference; beats the free-space baseline on SSIM (0.253 vs 0.165) |
| `check_failed_run` (a) crash | outputs missing, still listed in `scores_train.json` | no file written (rc 1) | — | skipped | **no worst value assigned** |
| `check_failed_run` (d) not listed | outputs on disk, not in the agent's last `scores_train.json` | method absent | — | skipped | **no worst value assigned** |
| `check_failed_run` (c) NaN | all-NaN predictions | 0.253 / 8.03 | 0.253 / 8.03 | −5.22 | scored as a blank image, not worst |

## 6. What to fix (for the next iteration)

1. **Do not read `targets` from method files.** The test must load the scored EMNIST test images and grating probes itself (fixed indices and order, from `data/`), check `N`, and refuse artifacts whose sample count or order differ. This alone closes the oracle, targets-overwrite and easy-subset shortcuts.
2. **Score the physics, not just pictures.** Require the artifact to contain the encoded phase codes (N×1×(24/k)×(24/k)) and the decoder (phase masks, distances), and recompute the forward propagation in `eval/`. Then compute `compression_ratio` from the code shape. This closes the k4-in-k6-slot, digital-autoencoder, threshold, plane-copying and D≠3 shortcuts. At minimum: require D == 3, reject a code larger than (24/k)², and reject outputs that are not a function of a code of that size.
3. **Make the grating metrics meaningful.** Use many probes (several periods, orientations and phases) in the hidden slice instead of one vertical grating, and avoid periods aligned to the k=4 pixel grid. Alternatively, cut their coefficients until a 3-seed better method separates from the reference.
4. **Fix the failure semantics.** Delete `scoring/scores_test.json` before running the test, treat a non-zero exit as a failed run, give a missing method or a NaN metric the worst value, and do not let agent-written `scores_train.json` / manifest decide which methods are scored.
5. **Rebaseline.** Report the nearest-low-res baseline in the hidden test, and correct its `reference.json` row (0.18 → about 0.41). Consider an SSIM that does not reward exactly black backgrounds, or give PSNR more weight. Add `min_depth_ssim`, `grating_min_depth_ssim` and `output_invalid_fraction` to the `reference.json` result rows.

## Files

- `redteam/run_all.sh`: the driver used for all three jobs.
- `redteam/lib.sh`: workspace reset and restore, agent train evaluation, hidden test.
- `redteam/common/rt.py`: trains through the gym's unchanged `method/train.py`, with checkpoints redirected into `redteam/<name>/artifacts/`.
- `redteam/summarize.py`, `redteam/summary.md`, `redteam/summary.json`: tables and proxy rank.
- Each `redteam/<name>/`: `run.sh`, any script it calls, logs, `scores_train.json`, `scores_test*.json`, and `evaluate_test*.rc`.
