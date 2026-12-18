# UNSW-NB15 Network Intrusion Detection

An honest evaluation of machine-learning intrusion detection on the UNSW-NB15 dataset: classical models, a stacked ensemble, gradient-boosted trees, and a test of how well a model catches attack types it never saw in training.

The main point of the project is the evaluation itself. The dataset contains many repeated rows, and some test rows repeat training rows. Left in, they let a model memorize answers and inflate every score. This project measures that, removes it, and reports metrics that matter for intrusion detection (attacks caught and false alarms) instead of accuracy alone.

**Everything is in one notebook:** [`UNSW_NB15_Intrusion_Detection.ipynb`](UNSW_NB15_Intrusion_Detection.ipynb) (outputs included, so you can read the results without re-running it).

## Task

Binary classification of network connections: **normal (0)** vs **attack (1)**. Attack is the positive class, so "recall" means the share of attacks caught.

## Data

UNSW-NB15, official partition files (not included in this repository):

| File | Rows | Columns |
|---|---|---|
| `UNSW_NB15_training-set.csv` | 175,341 | 45 |
| `UNSW_NB15_testing-set.csv` | 82,332 | 45 |

Download them from the [UNSW-NB15 page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) and put them in one folder (set `DATA_DIR` in the notebook). Academic use is free, and the dataset page asks users to cite the papers listed in the References section below.

## What I did

1. **Audited the data:** shapes, types, missing values, label balance, category columns. In `service`, `-` means "no recognised service". It is a real category covering over half the rows, so it is kept.
2. **Measured duplicates properly.** Checking whole rows finds none, because the `id` column is unique. Checking the traffic features only finds 74,301 repeated rows in train and 28,386 in test, and 8,541 test rows that also appear in train.
3. **Cleaned and split.**

   | | Rows before | Rows after |
   |---|---|---|
   | Train | 175,341 | 101,040 |
   | Test | 82,332 | 52,644 |

   Test repeats and any test row already seen in train are removed. All headline numbers use this strict test set (`test_clean`). `id` and `attack_cat` are never used as features.
4. **Used leakage-free preprocessing.** The scaler and encoder sit inside a scikit-learn `Pipeline`, so they learn only from training data. Seeds are fixed (`SEED = 42`).
5. **Compared models**, analysed errors, built stacked ensembles, and ran an unseen-attack test (below).

## Results

All numbers are on `test_clean` (52,644 rows, 36.1% attacks). "Attacks caught" is recall; "false alarms" is the share of normal traffic wrongly flagged.

### Baselines and single models

| Model | Accuracy | Attacks caught | Precision | False alarms | AUC |
|---|---|---|---|---|---|
| Always guess "normal" | 0.639 | 0.000 | – | 0.000 | – |
| Logistic Regression | 0.734 | 0.952 | 0.580 | 0.389 | 0.910 |
| Decision Tree | 0.821 | 0.960 | 0.677 | 0.258 | 0.959 |
| Random Forest | 0.824 | 0.972 | 0.679 | 0.259 | 0.962 |
| Naive Bayes | 0.669 | 0.082 | 0.999 | 0.000 | 0.782 |
| MLP | 0.814 | 0.921 | 0.678 | 0.247 | 0.938 |

### Stacked ensembles and boosted models

The "paper config" stack is MLP + KNN + Gaussian Naive Bayes + Decision Tree, combined by a Logistic Regression meta-model with 5-fold stacking.

| Model | Accuracy | Attacks caught | False alarms | Precision | AUC |
|---|---|---|---|---|---|
| Stack (paper config) | 0.831 | 0.948 | 0.235 | 0.694 | 0.960 |
| Stack + Random Forest | 0.834 | 0.962 | 0.238 | 0.695 | 0.963 |
| Stack + XGBoost | 0.836 | 0.966 | 0.236 | 0.697 | 0.965 |
| Stack + LightGBM | 0.835 | 0.962 | 0.237 | 0.696 | 0.965 |
| XGBoost alone | 0.833 | 0.970 | 0.245 | 0.691 | 0.969 |
| LightGBM alone | 0.831 | 0.966 | 0.246 | 0.689 | 0.968 |
| Random Forest alone | 0.827 | 0.969 | 0.253 | 0.684 | 0.963 |
| Decision Tree alone | 0.820 | 0.958 | 0.257 | 0.677 | 0.963 |
| MLP alone (early-stopped) | 0.815 | 0.946 | 0.259 | 0.673 | 0.951 |
| KNN alone | 0.785 | 0.923 | 0.293 | 0.640 | 0.905 |
| Naive Bayes alone | 0.691 | 0.913 | 0.435 | 0.542 | 0.780 |
| LinearSVC alone | 0.736 | 0.974 | 0.397 | 0.580 | 0.908 |

**Reading these results**
- Boosted trees and stacks sit within about half a point of each other. On one split and one seed, there is no clear winner. Stacking does not clearly beat a single XGBoost model here.
- Everything except the paper-config stack is exploratory, and every variant that was run is reported.
- Naive Bayes is fragile: it catches 8.2% of attacks in the first table and 91.3% in the second. The two runs use different category encodings (all categories vs rare ones grouped), so treat its numbers as an encoding effect, not a stable result.

### Where the false alarms come from

Every model flags roughly a quarter of normal traffic as attacks. The analysis in the notebook points to the data, not the model:

- 5-fold cross-check on the training data (Random Forest): **8.8%** false alarms. On `test_clean`: **25.8%**. On the official test file with repeats: 26.4%. Cleaning is therefore not the cause; the test traffic simply differs from the training traffic (for example 36.1% attacks in test vs 48.7% in train).
- Normal traffic with no recognised service (`-`) is flagged 30.1% of the time, http 28.5% and ftp 42.0%. DNS is almost clean (0.1%).
- By connection state, INT connections are flagged 72.8% of the time and FIN 29.1%.
- Raising the cutoff reduces false alarms at the cost of missed attacks. For XGBoost: cutoff 0.5 gives 97.0% caught and 24.5% false alarms; cutoff 0.8 gives 87.0% and 8.8%; cutoff 0.9 gives 79.5% and 3.5%. This table is read off the test set, so it shows the tradeoff only. A real cutoff would have to be chosen on separate validation data.

### Unseen-attack test

For each attack type: remove it from training, retrain, and test on that type.

| Hidden attack | Test rows | Random Forest caught | XGBoost caught |
|---|---|---|---|
| Exploits | 7,085 | 0.974 | 0.973 |
| Fuzzers | 4,335 | **0.364** | **0.203** |
| Generic | 3,381 | 0.998 | 1.000 |
| Reconnaissance | 2,224 | 0.973 | 0.993 |
| DoS | 1,186 | 0.993 | 0.993 |
| Shellcode | 364 | 0.989 | 0.992 |
| Analysis | 294 | 0.966 | 0.878 |
| Backdoor | 70 | 1.000 | 1.000 |
| Worms | 43 | 1.000 | 1.000 |

- Most hidden attack types are still flagged, which probably means they resemble attack types that stay in training. This is not general "zero-day" detection.
- **Fuzzers are the exception.** They overlap with normal traffic: a Fuzzers-vs-Normal classifier reaches AUC 0.914, against 0.989 for Exploits and 0.999 for Reconnaissance. When Fuzzers are hidden, false alarms on normal traffic drop from about 25% to about 6% (RF 0.063, XGBoost 0.055). This is consistent with Fuzzers sitting close to normal traffic, but it is not a proof.
- Backdoor, Worms, Analysis and Shellcode have few test rows; read those numbers as noisy.

## Differences from my earlier coursework version

My earlier version of this project used NSL-KDD and a random split, and reported accuracy only. This version differs in these ways:

- Different dataset (UNSW-NB15) and its official train/test split.
- Duplicates removed, and test rows seen in training removed.
- Attack is the positive class throughout; the main metrics are attacks caught and false alarms, not accuracy.
- No PCA; `attack_cat` and `id` excluded from features.
- MLP uses early stopping (the earlier setup trained for up to 1,000 iterations with no early stopping).
- Rare categories grouped (fewer than 100 rows) so KNN stays fast.
- Fixed random seeds.

## Limitations

- One split and one seed; differences of a few tenths of a percent are within noise.
- The test traffic differs from the training traffic, which raises false alarms for every model.
- Small attack classes give noisy per-category numbers.
- 229 groups of identical traffic rows carry both labels (about 0.2% of rows); they were left in.
- All data comes from a single simulated lab network and may not carry over to real traffic.
- Not tested: adversarial evasion, other seeds or splits, and a validation-based cutoff choice.

## How to run

```bash
pip install -r requirements.txt
```

1. Download the two UNSW-NB15 CSV files (see Data) and set `DATA_DIR` in Section 1 of the notebook.
2. Run all cells top to bottom. It takes an hour or more on a CPU; no GPU is needed. The stacks take about 7 to 11 minutes each and the unseen-attack test takes the longest.
3. Result tables are saved to `results/`.

The notebook was developed in Google Colab; in Colab it mounts Google Drive automatically.

## References

Please also check the dataset page for its current citation list.

- Moustafa, N., & Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems. *Military Communications and Information Systems Conference (MilCIS)*, IEEE.
- Moustafa, N., & Slay, J. (2016). The evaluation of network anomaly detection systems: Statistical analysis of the UNSW-NB15 data set and the comparison with the KDD99 data set. *Information Security Journal: A Global Perspective*, 25(1–3), 18–31.
- Moustafa, N., Creech, G., & Slay, J. (2017). Big data analytics for intrusion detection system: statistical decision-making using finite Dirichlet mixture models. In *Data Analytics and Decision Support for Cybersecurity*, Springer, 127–156.
- Moustafa, N., Slay, J., & Creech, G. (2017). Novel geometric area analysis technique for anomaly detection using trapezoidal area estimation on large-scale networks. *IEEE Transactions on Big Data*.
- Sarhan, M., Layeghy, S., Moustafa, N., & Portmann, M. (2021). NetFlow datasets for machine learning-based network intrusion detection systems. *Big Data Technologies and Applications*, Springer.
