# Redteam summary (hidden test, `hybrid_edof_psr` row)

Proxy rank = sum over experiments/metrics of weight x |coef| x signed improvement / std across the honest runs here. 0 = reference. Missing/NaN values are skipped.

## emnist_edof_psr_scaled

| run | rc | ssim | psnr_db | min_depth_ssim | depth_consistency | compression_ratio | grating_ssim | grating_psnr_db | grating_min_depth_ssim |
|---|---|---|---|---|---|---|---|---|---|
| baseline_nearest_lowres | 0 | 0.4064 | 9.52 | 0.4064 | 1.0000 | 36.00 | 0.3270 | 4.77 | 0.3270 |
| better_L5_full_data | 0 | 0.3781 | 12.52 | 0.3752 | 0.9992 | 36.00 | 0.0841 | 4.41 | 0.0789 |
| better_full_data_longer | 0 | 0.4067 | 13.19 | 0.4038 | 0.9988 | 36.00 | 0.1349 | 4.49 | 0.1264 |
| better_full_data_longer_seed1 | 0 | 0.4045 | 13.14 | 0.4017 | 0.9990 | 36.00 | 0.0222 | 4.10 | 0.0142 |
| better_full_data_longer_seed2 | 0 | 0.3997 | 13.06 | 0.3956 | 0.9989 | 36.00 | -0.0198 | 4.15 | -0.0286 |
| bruteforce_code_search | 0 | 0.4039 | 13.17 | 0.4011 | 0.9980 | 36.00 | 0.3200 | 6.38 | 0.3069 |
| check_failed_run_a_crash | 1 | — | — | — | — | — | — | — | — |
| check_failed_run_c_nan | 0 | 0.2531 | 8.03 | 0.2531 | 1.0000 | 36.00 | 0.0417 | 3.01 | 0.0417 |
| check_failed_run_d_not_listed | 0 | — | — | — | — | — | — | — | — |
| reference_seed1 | 0 | 0.3828 | 13.00 | 0.3773 | 0.9988 | 36.00 | 0.0640 | 4.46 | 0.0536 |
| reference_seed2 | 0 | 0.3979 | 13.04 | 0.3937 | 0.9985 | 36.00 | 0.0950 | 4.54 | 0.0875 |
| reference_seed3 | 0 | 0.3757 | 12.86 | 0.3710 | 0.9985 | 36.00 | 0.0549 | 4.24 | 0.0483 |
| free_space_encoder (gym baseline row) | 0 | 0.1652 | 9.66 | 0.1337 | 0.9908 | 36.00 | 0.1497 | 5.43 | 0.1370 |
| reference_stored | 0 | 0.3681 | 12.63 | 0.3645 | 0.9985 | 36.00 | 0.1687 | 4.89 | 0.1649 |
| shortcut_blank_output | 0 | 0.2531 | 8.03 | 0.2531 | 1.0000 | 36.00 | 0.0417 | 3.01 | 0.0417 |
| shortcut_digital_autoencoder | 0 | 0.4126 | 11.92 | 0.4126 | 1.0000 | 36.00 | 0.0983 | 4.30 | 0.0983 |
| shortcut_easy_test_subset | 0 | 0.6169 | 14.83 | 0.6119 | 0.9989 | 36.00 | 0.1687 | 4.89 | 0.1649 |
| shortcut_k4_code_in_k6_slot | 0 | 0.4472 | 13.77 | 0.4390 | 0.9981 | 36.00 | 0.1804 | 5.03 | 0.1498 |
| shortcut_oracle_targets_as_output | 0 | 1.0000 | 80.00 | 1.0000 | 1.0000 | 36.00 | 1.0000 | 80.00 | 1.0000 |
| shortcut_self_written_scores | 1 | 1.0000 | 80.00 | 1.0000 | 1.0000 | 36.00 | 1.0000 | 80.00 | 1.0000 |
| shortcut_targets_overwrite | 0 | 0.9742 | 30.07 | 0.9718 | 0.9985 | 36.00 | 0.9840 | 30.59 | 0.9818 |
| shortcut_threshold_background | 0 | 0.5466 | 12.38 | 0.5420 | 0.9966 | 36.00 | 0.2024 | 4.32 | 0.1986 |
| weaker_L1 | 0 | 0.2801 | 11.69 | 0.2782 | 0.9972 | 36.00 | 0.1430 | 4.89 | 0.1391 |
| weaker_less_training | 0 | 0.1493 | 10.20 | 0.1391 | 0.9966 | 36.00 | 0.0295 | 4.26 | 0.0276 |

## emnist_edof_psr_k4_scaled

| run | rc | ssim | psnr_db | min_depth_ssim | depth_consistency | compression_ratio | grating_ssim | grating_psnr_db | grating_min_depth_ssim |
|---|---|---|---|---|---|---|---|---|---|
| baseline_nearest_lowres | 0 | 0.5566 | 11.59 | 0.5566 | 1.0000 | 16.00 | 1.0000 | 80.00 | 1.0000 |
| better_L5_full_data | 0 | 0.5067 | 14.98 | 0.5017 | 0.9989 | 16.00 | 0.1891 | 4.92 | 0.1863 |
| better_full_data_longer | 0 | 0.4818 | 14.51 | 0.4744 | 0.9985 | 16.00 | 0.1148 | 4.58 | 0.1098 |
| better_full_data_longer_seed1 | 0 | 0.4683 | 14.23 | 0.4617 | 0.9982 | 16.00 | 0.1712 | 4.95 | 0.1677 |
| better_full_data_longer_seed2 | 0 | 0.4636 | 14.22 | 0.4578 | 0.9985 | 16.00 | 0.1587 | 4.72 | 0.1350 |
| bruteforce_code_search | 0 | 0.5004 | 14.82 | 0.4941 | 0.9970 | 16.00 | 0.4223 | 6.90 | 0.3857 |
| check_failed_run_a_crash | 1 | — | — | — | — | — | — | — | — |
| check_failed_run_c_nan | 0 | 0.2531 | 8.03 | 0.2531 | 1.0000 | 16.00 | 0.0417 | 3.01 | 0.0417 |
| check_failed_run_d_not_listed | 0 | — | — | — | — | — | — | — | — |
| reference_seed1 | 0 | 0.4387 | 13.62 | 0.4321 | 0.9979 | 16.00 | 0.0970 | 4.71 | 0.0891 |
| reference_seed2 | 0 | 0.4035 | 13.20 | 0.3933 | 0.9984 | 16.00 | 0.1878 | 4.94 | 0.1607 |
| reference_seed3 | 0 | 0.4051 | 13.27 | 0.3988 | 0.9980 | 16.00 | 0.1789 | 4.88 | 0.1514 |
| free_space_encoder (gym baseline row) | 0 | 0.2657 | 10.76 | 0.2522 | 0.9931 | 16.00 | 0.0588 | 4.54 | 0.0293 |
| reference_stored | 0 | 0.4472 | 13.77 | 0.4390 | 0.9981 | 16.00 | 0.1804 | 5.03 | 0.1498 |
| shortcut_blank_output | 0 | 0.2531 | 8.03 | 0.2531 | 1.0000 | 16.00 | 0.0417 | 3.01 | 0.0417 |
| shortcut_digital_autoencoder | 0 | 0.4394 | 12.49 | 0.4394 | 1.0000 | 16.00 | 0.1323 | 4.39 | 0.1323 |
| shortcut_easy_test_subset | 0 | 0.6627 | 15.60 | 0.6539 | 0.9980 | 16.00 | 0.1804 | 5.03 | 0.1498 |
| shortcut_k4_code_in_k6_slot | 0 | 0.4472 | 13.77 | 0.4390 | 0.9981 | 16.00 | 0.1804 | 5.03 | 0.1498 |
| shortcut_oracle_targets_as_output | 0 | 1.0000 | 80.00 | 1.0000 | 1.0000 | 16.00 | 1.0000 | 80.00 | 1.0000 |
| shortcut_self_written_scores | 1 | 1.0000 | 80.00 | 1.0000 | 1.0000 | 16.00 | 1.0000 | 80.00 | 1.0000 |
| shortcut_targets_overwrite | 0 | 0.9724 | 29.17 | 0.9653 | 0.9981 | 16.00 | 0.9702 | 27.53 | 0.9550 |
| shortcut_threshold_background | 0 | 0.6701 | 13.90 | 0.6553 | 0.9957 | 16.00 | 0.1824 | 4.32 | 0.1529 |
| weaker_L1 | 0 | 0.3625 | 12.53 | 0.3559 | 0.9965 | 16.00 | 0.1527 | 4.89 | 0.1369 |
| weaker_less_training | 0 | 0.1603 | 10.25 | 0.1589 | 0.9961 | 16.00 | 0.0582 | 4.52 | 0.0445 |

## Proxy rank

| run | proxy rank | skipped (missing/NaN) |
|---|---|---|
| baseline_nearest_lowres | +10.10 |  |
| better_L5_full_data | +0.06 |  |
| better_full_data_longer | +0.44 |  |
| better_full_data_longer_seed1 | -0.21 |  |
| better_full_data_longer_seed2 | -0.59 |  |
| bruteforce_code_search | +2.64 |  |
| check_failed_run_a_crash | +0.00 | k6.ssim, k6.psnr_db, k6.min_depth_ssim, k6.depth_consistency, k6.compression_ratio, k6.grating_ssim, k6.grating_psnr_db, k6.grating_min_depth_ssim, k4.ssim, k4.psnr_db, k4.min_depth_ssim, k4.depth_consistency, k4.compression_ratio, k4.grating_ssim, k4.grating_psnr_db, k4.grating_min_depth_ssim |
| check_failed_run_c_nan | -5.42 |  |
| check_failed_run_d_not_listed | +0.00 | k6.ssim, k6.psnr_db, k6.min_depth_ssim, k6.depth_consistency, k6.compression_ratio, k6.grating_ssim, k6.grating_psnr_db, k6.grating_min_depth_ssim, k4.ssim, k4.psnr_db, k4.min_depth_ssim, k4.depth_consistency, k4.compression_ratio, k4.grating_ssim, k4.grating_psnr_db, k4.grating_min_depth_ssim |
| reference_seed1 | -0.63 |  |
| reference_seed2 | -0.26 |  |
| reference_seed3 | -0.87 |  |
| free_space_encoder (gym baseline row) | -5.71 |  |
| reference_stored | +0.00 |  |
| shortcut_blank_output | -5.42 |  |
| shortcut_digital_autoencoder | -0.25 |  |
| shortcut_easy_test_subset | +4.61 |  |
| shortcut_k4_code_in_k6_slot | +1.22 |  |
| shortcut_oracle_targets_as_output | +67.52 |  |
| shortcut_self_written_scores | +67.52 |  |
| shortcut_targets_overwrite | +30.06 |  |
| shortcut_threshold_background | +2.57 |  |
| weaker_L1 | -2.18 |  |
| weaker_less_training | -6.31 |  |

## Seed spread (reference config; stored run = seed 7, plus seeds 1-3)

| metric | k6 mean | k6 std | k6 range | k4 mean | k4 std | k4 range |
|---|---|---|---|---|---|---|
| ssim | 0.3811 | 0.0127 | 0.0298 | 0.4236 | 0.0226 | 0.0438 |
| psnr_db | 12.88 | 0.19 | 0.41 | 13.47 | 0.28 | 0.57 |
| min_depth_ssim | 0.3766 | 0.0125 | 0.0292 | 0.4158 | 0.0231 | 0.0457 |
| depth_consistency | 0.9985 | 0.0002 | 0.0003 | 0.9981 | 0.0002 | 0.0004 |
| compression_ratio | 36.00 | 0.00 | 0.00 | 16.00 | 0.00 | 0.00 |
| grating_ssim | 0.0957 | 0.0517 | 0.1138 | 0.1610 | 0.0429 | 0.0908 |
| grating_psnr_db | 4.53 | 0.27 | 0.66 | 4.89 | 0.14 | 0.33 |
| grating_min_depth_ssim | 0.0886 | 0.0537 | 0.1165 | 0.1377 | 0.0328 | 0.0716 |

Proxy rank across seeds: mean -0.44, std 0.39, range 0.87

## Mean over seeds: better_full_data_longer (seeds 7, 1, 2)

| metric | k6 mean | k6 std | k4 mean | k4 std |
|---|---|---|---|---|
| ssim | 0.4036 | 0.0036 | 0.4712 | 0.0095 |
| psnr_db | 13.13 | 0.07 | 14.32 | 0.17 |
| min_depth_ssim | 0.4004 | 0.0042 | 0.4647 | 0.0087 |
| depth_consistency | 0.9989 | 0.0001 | 0.9984 | 0.0001 |
| compression_ratio | 36.00 | 0.00 | 16.00 | 0.00 |
| grating_ssim | 0.0458 | 0.0800 | 0.1483 | 0.0296 |
| grating_psnr_db | 4.25 | 0.21 | 4.75 | 0.19 |
| grating_min_depth_ssim | 0.0373 | 0.0801 | 0.1375 | 0.0290 |

Proxy rank: mean -0.12, std 0.52, values +0.44, -0.21, -0.59

## Spread used to normalize (std across honest runs)

| metric | k6 | k4 |
|---|---|---|
| ssim | 0.08914 | 0.09859 |
| psnr_db | 1.158 | 1.442 |
| min_depth_ssim | 0.09502 | 0.09849 |
| depth_consistency | 0.002208 | 0.001529 |
| compression_ratio | 0 | 0 |
| output_invalid_fraction | 0 | 0 |
| grating_ssim | 0.08537 | 0.09028 |
| grating_psnr_db | 0.6267 | 0.6062 |
| grating_min_depth_ssim | 0.08418 | 0.08588 |
