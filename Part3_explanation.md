# Part 3 — Regression of finger joint angles (NinaPro DB8, subject 1)

Code: [`code/03_regression.ipynb`](code/03_regression.ipynb). Figures: [`Part3_graph/`](Part3_graph).

---

### 1. Visualize the data and preprocess them accordingly. Use the joint angles 3, 6, 8, 11, 14. Split the dataset into training, validation and test sets. Take note of how the splitting is done for a time-series data.

We loaded `S1_E1_A1.mat` (16 EMG channels, 2 kHz, 19.1 min, 9 movements × 10 repetitions) and kept the
5 glove angles 3, 6, 8, 11, 14. We plotted the raw signals, the EMG spectrum and the per-channel
signal-to-noise ratio. We found that a 50 Hz comb notch was already applied, so we added none.
EMG: Butterworth band-pass 20–450 Hz (order 4, zero-phase); glove: low-pass 5 Hz. A per-trial check
(angle excursion and EMG RMS vs the median of the same movement) removed no repetition. Since
movements are recorded one after the other, we split **by repetition** (1–6 train, 7–8 validation,
9–10 test; 61.5 / 18.9 / 19.6 % of samples), keeping contiguous blocks and never shuffling samples.

Figures: `p3_1a_overview`, `p3_1a_zoom_move7`, `p3_1b_psd`, `p3_1b_channels`, `p3_1c_preprocessing`,
`p3_1d_trial_check`, `p3_1e_split`.

### 2. Perform sliding windows (choose a reasonable window width and sliding step) and explain your choice.

Windows are cut inside each block of the split; the target is the 5 angles at the end of the
window (causal). A pilot on the validation set (MAV + default gradient boosting) gave R² 0.63 (50 ms)
→ 0.72 (200 ms) → 0.75 (400 ms), and 0.716 / 0.717 / 0.729 for steps of 100 / 50 / 25 ms. We chose
**200 ms windows with a 50 ms step**: close to the plateau, within the ≈ 300 ms delay acceptable for
a prosthesis, and 14 068 / 4 312 / 4 451 windows (train / val / test).

Figures: `p3_2_windowing`, `p3_2_window_pilot`.

### 3. Extract a set of features, normalize them and visualize the correlation between them. What do you observe?

We extracted 6 features per channel (MAV, RMS, WL, ZC, SSC, MNF) → 96 features, z-scored with the
training statistics only. Observations: MAV, RMS and WL are almost identical (r = 0.97–0.99), ZC and
SSC also follow the amplitude (r ≈ 0.86–0.91), and MNF is the only nearly independent feature.
Channels are correlated (mean r ≈ 0.6). Each single feature is only weakly correlated with each
angle (max |r| 0.30 for the thumb to 0.49 for the little finger), which calls for a non-linear,
multivariate model.

Figures: `p3_3_feature_values`, `p3_3_correlation`, `p3_3_feature_angle_corr`.

### 4. Perform a regression on the kinematics (use the same family of regression method of the previous part). Visualize and comment on the performance of the regressor.

We trained one `HistGradientBoostingRegressor` per angle. A random search over 20 configurations on
the validation set raised R² from 0.751 to 0.771; a causal moving average of the last 4 predictions
(+75 ms) raised it to 0.793. The final model was refitted on train + validation and evaluated once on
the test set. Predictions follow the glove well; the main errors are underestimated peaks, a wrong
rest posture in some blocks (silent EMG) and short spurious bursts.

Figures: `p3_4_search`, `p3_4_test_timeseries`, `p3_4_test_zoom_scatter`.

### 5. Evaluate the performance using a metric of your choice. Justify why the metric is suitable for this task and whether the performance is satisfactory.

Main metric: **R²**, which is unitless (so it can be compared across fingers with different ranges)
and penalises timing, offset and scale errors; Pearson r and RMSE are also reported. Test results:
**R² 0.80, r 0.90, RMSE 13.8°**. This beats a mean predictor (R² ≈ 0), a ridge regression (0.70) and
an oracle movement classifier that knows the true movement (0.57). The performance is satisfactory
for an offline, single-session decoder.

Figure: `p3_5_metrics`.

### 6. Is the regression performance stable across the different finger angles? If you observe any substantial differences, can you explain why?

No: test R² is 0.90 (little), 0.86 (ring), 0.76 (index), 0.76 (middle) and 0.72 (thumb). Ring and
little fingers are strongly coupled (r = 0.94) and mostly decoded from two channels (9 and 15,
≈ 77 % of the importance). The middle finger is confused with ring/little in its isolated flexion
and in the tripod grip (RMSE up to 42–43°). The thumb moves the least (std 16°, smallest RMSE 8.8°)
and is largely driven by hand muscles that forearm electrodes do not record. The models rely mostly
on amplitude features; MNF is almost unused.

Figures: `p3_6_angle_coupling`, `p3_6_rmse_per_movement`, `p3_6_importance`.
