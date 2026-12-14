# CMPE 257-01: Early Prediction of Reading Performance

A reproduction and extension of Shangguan et al., *Scalable Early Childhood Reading Performance Prediction* (NeurIPS 2024 Datasets & Benchmarks Track), on the released Enhanced Core Reading Instruction (ECRI) dataset.

| | |
|---|---|
| Paper | [NeurIPS 2024 D&B](https://papers.neurips.cc/paper_files/paper/2024/hash/862170d83a17b7c2ef3c5a58e7f1992d-Abstract-Datasets_and_Benchmarks_Track.html) |
| Dataset | [ecri-data/ECRI-Dataset](https://github.com/ecri-data/ECRI-Dataset/tree/main/ECRI) (CC BY-NC-SA 4.0) |
| Final presentation | [`257-01 Final Presentation-Submission.pdf`](257-01%20Final%20Presentation-Submission.pdf) |
| Project proposal | [`CMPE-257-01_Project-Proposal.pdf`](CMPE-257-01_Project-Proposal.pdf) |
| Neural-network report | [`reports/Supriya_Neural_Network_REPORT.md`](reports/Supriya_Neural_Network_REPORT.md) |
| Live demo | [Open the interactive demo](https://ragwort15.github.io/cmpe257-early-reading-prediction/reports/Demo.html) (runs in the browser, nothing to install) |
| Demo code | [`reports/Demo.html`](reports/Demo.html) (single file); source code in [`demo/`](demo/README.md) |

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [Repository status](#2-repository-status)
3. [The paper: problem, motivation and contributions](#3-the-paper-problem-motivation-and-contributions)
4. [Technical background](#4-technical-background)
5. [Data and preprocessing](#5-data-and-preprocessing)
6. [Experimental setup](#6-experimental-setup)
7. [Results](#7-results)
8. [Critical analysis and discussion](#8-critical-analysis-and-discussion)
9. [Reproducing the results](#9-reproducing-the-results)
10. [Repository structure](#10-repository-structure)
11. [Team and contributions](#11-team-and-contributions)
12. [Citation and license](#12-citation-and-license)

---

## 1. Summary of findings

- **The paper's traditional baselines reproduce.** Our Logistic Regression and XGBoost are within about 0.02 accuracy of the paper's Table 1 on the same rows and folds.
- **The paper's neural-network advantage does not reproduce under our implementation.** Our MLPs and MaskMLP are about 0.08 accuracy below the paper, and MaskMLP is not better than a plain MLP (ranked 5th–6th of 6 models in all 8 Table 1 settings, against 1st–2nd in the paper).
- **The neural results are very sensitive to checkpoint selection.** Choosing each neural model's epoch on the test fold, a diagnostic that uses test labels, closes most of the gap (from −0.080 to −0.025). This shows how much the choice matters; it does not show how the authors selected their checkpoints.
- **Simple linear models are as good as anything.** On every setting we ran, Logistic or Linear Regression is within noise of Random Forest, XGBoost, SVM and the neural networks (accuracy about 0.60–0.65, ROC AUC about 0.61–0.68).
- **The data sets the ceiling.** In a t-SNE projection, high- and low-growth students are mixed: only 55 % of a student's 10 nearest neighbours share their label, against 50 % by chance.
- **The paper's "AUC" values match balanced accuracy.** In all 10 Table 5 rows we checked, the reported AUC equals (sensitivity + specificity) / 2 to within rounding. ROC AUC computed on 0/1 predictions instead of probabilities gives the same number.
- **MaskMLP's cosine pretraining collapses.** In all 22 cosine runs the encoder maps every student to almost the same embedding. Collapse-resistant losses avoid this but do not improve accuracy.
- **The start-of-year score on the same skill is the most important feature**, as in the paper.

## 2. Repository status

The `main` branch is the **feature-complete version presented at the final presentation on 2026-11-20**. All models, experiments and results shown in the presentation were committed on or before that date.

Changes after the presentation are limited to what the course allows: bug fixes, documentation and README improvements, minor cleanup, and reproducibility fixes. No new models, model changes or new experiments have been added since. The presentation slides were updated on 2026-12-11 for the final submission (`257-01 Final Presentation-Submission.pdf`). The presented demo (`reports/Demo.html`) was committed to the `anupama` branch on 2026-11-19 and merged into `main`, unchanged, on 2026-12-11 together with its source in `demo/`. The Git history can be used to verify this.

## 3. The paper: problem, motivation and contributions

### Research problem

Given information available at the **start of the school year** (fall reading scores, student characteristics and classroom information), predict whether a young, at-risk reader will make **above-average reading growth** by spring. Two binary targets are predicted, one for each Woodcock Reading Mastery subtest:

- **Word Identification** (`RMwidRS_target`): reading real words.
- **Word Attack** (`RMwdaRS_target`): decoding nonsense words (phonics).

### Motivation

Reading difficulties identified in kindergarten and first grade are far easier to address than those found later. Schools already collect screening scores, but deciding which students need extra intervention is usually done by hand. A model that flags students likely to fall behind could help teachers target support early. Two practical problems make this hard: real school records are **incomplete** (students miss test days, classroom data are patchy), and **labelled outcomes are scarce** because spring outcome tests are given to few students.

### Contributions of the paper

1. **The ECRI dataset**: a public, de-identified dataset from a randomised controlled trial of a first-grade reading intervention, with 6,916 students, 44 schools and 172 teachers, and assessments at fall, winter and spring.
2. **A benchmark** of traditional and deep tabular models (Logistic Regression, XGBoost, MLPs with three missing-value strategies, and other tabular deep-learning methods) under school- and student-grouped cross-validation.
3. **MaskMLP**: a self-supervised pretraining method. An MLP encoder is pretrained without labels on all students by making its embedding of a student robust to randomly masked features, then fine-tuned on the labelled students. The paper reports that MaskMLP is the best model in most settings.
4. **Analyses**: feature importance, accuracy by amount of progress, t-SNE of embeddings, a pretraining-loss ablation, and a subgroup bias analysis.

### Relevant prior work

- **Early-warning and screening for reading**: universal screeners such as DIBELS (Nonsense Word Fluency, Oral Reading Fluency, both ECRI features) are the standard tools for flagging at-risk readers, usually with fixed cut scores rather than learned models.
- **Machine learning on tabular data**: gradient-boosted trees (XGBoost) and Logistic Regression remain strong baselines on small tabular datasets, where deep models often do not win.
- **Deep and self-supervised tabular learning**: TabNet (attention over features), VIME and SCARF (self-supervised pretraining by masking or corrupting features) and GRAPE (graph-based learning with missing values) are the methods MaskMLP is positioned against. MaskMLP is closest to VIME and SCARF: it uses masking as the augmentation and a cosine similarity objective.

### Our scope

We reproduce the paper's **Table 1** (traditional models, three MLPs and MaskMLP, school- and student-grouped, all students and the intervention group), its **feature importance** (Fig. 4, Table 5), **progress breakdown** (Fig. 2), **t-SNE** (Fig. 3) and **loss ablation** (Table 4). We also add baselines the paper does not report (Linear Regression, Decision Trees, Lasso/Ridge Logistic Regression, SVM, Random Forest, Naive Bayes, kNN) and two extensions: robustness to missing data and scarce labels, and an embedding-collapse investigation. Subgroup bias analysis (Table 2) and the TabNet / GRAPE / VIME / SCARF baselines are out of scope.

## 4. Technical background

### Problem formulation

For student *i* with fall feature vector $x_i \in \mathbb{R}^{16}$ (some entries possibly missing), the label is

$$y_i = \mathbb{1}\left[\,\text{gain}_i > \overline{\text{gain}}_{\text{control}}\,\right], \qquad \text{gain}_i = \text{spring score}_i - \text{fall score}_i,$$

where $\overline{\text{gain}}_{\text{control}}$ is the mean gain of the control group (`Tx == 0`) over all 946 labelled students (about 26.3 points for Word ID and 10.8 for Word Attack). We rebuilt all 946 labels from the raw scores and all match the released labels (`anupama_data_collinearity.ipynb`). Among the 706 complete students, 54 % (Word ID) and 59 % (Word Attack) are labelled 1, so always predicting 1 already gives 0.54–0.59 accuracy.

The targets measure **growth**, not reading level, which is harder to predict: a student who starts low may grow a lot or little.

### Models

| Model | Idea | Loss / objective | Key assumption |
|---|---|---|---|
| Logistic Regression | Linear decision boundary on standardised features | Binary cross-entropy $-[y\log p + (1-y)\log(1-p)]$, $p=\sigma(w^\top x+b)$, plus $\tfrac{1}{2C}\lVert w\rVert_2^2$ | Log-odds linear in the features |
| Lasso / Ridge Logistic Regression | Logistic Regression with a tuned penalty | BCE $+\ \tfrac{1}{C}\lVert w\rVert_1$ (L1, sparse) or $\tfrac{1}{2C}\lVert w\rVert_2^2$ (L2, shrinkage) | As above |
| Linear Regression | Predict the gain, then threshold at the control-group mean | Squared error $(\text{gain}-\hat{\text{gain}})^2$ | Gain linear in the features |
| Decision Tree (classifier / regressor) | Recursive axis-aligned splits | Gini impurity / squared error at each split | Piecewise-constant relationship |
| Random Forest | Average of decorrelated bootstrapped trees | Gini, averaged over trees | Variance reduction by bagging |
| XGBoost | Additive trees fitted to gradients | $\sum_i \ell(y_i,\hat y_i) + \sum_k \big(\gamma T_k + \tfrac{\lambda}{2}\lVert w_k\rVert^2\big)$ with logistic loss | Boosting with regularised trees |
| SVM (linear / RBF) | Maximum-margin boundary, optionally in a kernel space | Hinge loss $\max(0, 1-y f(x))$ + $\tfrac{1}{2}\lVert w\rVert^2$ | Classes separable with a margin |
| Gaussian Naive Bayes | Bayes' rule with per-class Gaussians | Maximum likelihood | Features independent given the class |
| kNN | Majority vote of the *k* nearest students | None (lazy) | Similar students have similar outcomes |
| MLP (Zeros / Mean / Indicator) | 3 hidden layers × 64 units, ReLU | BCE | Missing values filled with 0, the mean, or the mean plus a missing flag per feature |
| MaskMLP | Self-supervised pretraining, then fine-tuning | Pretraining: Eq. 1 below; fine-tuning: BCE | Masked and unmasked views of a student should embed alike |

### MaskMLP (paper Eq. 1)

Missing features are encoded as −1. For each student, a masked copy $\tilde{x}_i$ is made by setting exactly 25 % of the **observed** features to −1. The encoder $f$ is pretrained on all 6,916 students, without labels, to make the two embeddings point the same way:

$$\mathcal{L}_{\text{pretrain}} = \frac{1}{N}\sum_{i=1}^{N}\Big(1 - \cos\big(f(x_i),\, f(\tilde{x}_i)\big)\Big).$$

A classification head is then added and the whole network is fine-tuned with binary cross-entropy on the labelled students.

**Why it can collapse.** Eq. 1 only pulls the two views of the same student together. Nothing pushes different students apart, so a constant embedding $f(x)=c$ gives zero loss. We measure this and test two fixes: the paper's **contrastive** loss (also push away a random other student) and a **SimSiam-style** loss (predictor plus stop-gradient, our extension).

### Optimisation

Neural models: Adam, learning rate 1e-3, batch size 64, up to 100 pretraining and 100 fine-tuning epochs, early stopping (patience 15) on a grouped 20 % validation split of the training fold. Inputs are min-max scaled so −1 stays the only negative value. Traditional models use scikit-learn / XGBoost solvers; hyperparameters are listed in [Section 6](#6-experimental-setup).

### Metrics

| Metric | Definition | Why |
|---|---|---|
| Accuracy | Share of correct labels at threshold 0.5 | Paper's main metric |
| Balanced accuracy | (sensitivity + specificity) / 2 | Matches the paper's reported "AUC" values (10 of 10 Table 5 rows checked); robust to the 55/45 class split |
| PR-AUC | Area under the precision–recall curve (average precision) | The metric the paper's text names; uses probabilities |
| ROC AUC | Area under the ROC curve | Threshold-free ranking quality |
| Fold SD | Standard deviation over the 5 folds (or seeds × folds) | Shows how much results vary between groups of schools |

Significance between MaskMLP and the MLPs uses a paired t-test over folds, as in the paper.

### Assumptions we make explicit

- **Generalisation to unseen schools.** School-grouped CV assumes new schools come from the same distribution as the 44 in the data.
- **Transductive pretraining.** Following the paper, MaskMLP pretraining sees the unlabelled inputs of test students. We also run training-only pretraining to check this does not inflate results.
- **Missing at random.** Mean filling and random masking assume values are missing at random; in schools, absence on test days may not be.

## 5. Data and preprocessing

### Dataset

| | Count |
|---|---|
| Students | 6,916 (6,803 in `ECRIDataSet.csv`; all 6,916 rebuilt from `ECRIRawData.csv`) |
| Schools / teachers | 44 / 172 |
| Students with a Woodcock label | 946 (almost all Tier 2, at-risk) |
| Labelled students with no missing reading assessment (paper's rule) | 936 per target |
| Labelled students with all 16 features | 706 (from 42 schools) |

### Features (paper Table 3)

| Group | Features |
|---|---|
| Fall reading assessments (8) | `NWFcls`, `NWFwrc` (Nonsense Word Fluency), `ORFwc` (Oral Reading Fluency), `SAwrS`, `SAsrS`, `SAtoS` (Stanford), `RMwidRS`, `RMwdaRS` (Woodcock) |
| Student (3) | `Gender`, `Tx` (intervention group), `Age1b` (age in months) |
| Classroom and teacher (5) | `Tier2_N` (at-risk students in class), `TKPctCrct` (teacher knowledge), `grp_rate`, `rcmistot`, `gnrl_fid` (instruction quality / fidelity) |

IDs (`StuID`, `SchlID`, `TeachID`) are never used as features. `SchlID` defines the CV groups.

### Three evaluation-row settings

| Setting | Rows per target | Missing values | Used by |
|---|---|---|---|
| **Complete** | 706 | None | Baselines, Random Forest, XGBoost, Naive Bayes, SVM, t-SNE; neural sensitivity check |
| **Paper rule** | 936 | Some classroom features (230 students) | Primary neural-network reproduction and Table 1 comparison |
| **All labelled** | 946 | Some reading and classroom features | Neural sensitivity check |

The paper's rule (exclude students with missing reading assessments) leaves 936 students, and the classroom features still missing among them explain why the paper's Zeros, Mean and Indicator MLPs give different results.

### Preprocessing pipeline

1. `src/build_dataset.py` builds `data/processed/ecri_combined.csv` from the three raw ECRI files: one row per student, fall features only, constant columns removed, school metadata joined, spring scores and gains added (to build targets only). Column guide: [`data/processed/README.md`](data/processed/README.md).
2. `notebooks/megha_paper_preprocessing.ipynb` selects the 16 paper features and the 706 complete students and saves `data/processed/paper_complete_706.csv`.
3. **Everything fitted to data (scaling, imputation, missing flags, feature selection, hyperparameters) is fitted inside the training fold only**, using scikit-learn `Pipeline`s, so no information from the test schools leaks into training.
4. Neural models: min-max scaling per fold, missing values set to −1 (MaskMLP) or filled per strategy (MLPs).

### Leakage controls

- Spring scores and gains are never features.
- Winter (`*_mid`) scores are excluded from all main results.
- No school appears in both the training and test folds (checked in `megha_paper_preprocessing.ipynb`).
- Test labels are never used for model selection, except in one clearly labelled diagnostic run (`--select-on-test`).

## 6. Experimental setup

### Cross-validation

- **Five-fold `GroupKFold` by school** (main setting): every school is entirely in one fold, so scores show performance on schools the model has never seen.
- **Five-fold grouped by student**, as in the paper, reported for the baselines and neural models.
- The folds are deterministic, so all members' models on the 706 rows use **identical folds**. The neural-network code re-trains Logistic Regression and XGBoost on its own folds and rows as a controlled reference.
- Neural results: primary setting averaged over **5 seeds (42–46) × 5 folds**; sensitivity settings over 3 seeds.

### Hyperparameters

Unless stated otherwise, every setting is chosen **inside** each outer training fold by an inner 4-fold `GroupKFold` on school, scored by ROC AUC, so the outer test schools are never used for selection.

| Model | Search space | How chosen |
|---|---|---|
| Logistic Regression | L2, `C = 1` (default); tuned check over 11 values of `C` in [0.001, 100] | Inner grouped CV; tuned C gave 0.639 / 0.613 accuracy vs 0.640 / 0.611 with C = 1 |
| Lasso LR | `C ∈ {0.01, 0.03, 0.1, 0.3, 1}`, liblinear | Inner grouped CV |
| Ridge LR | `C ∈ {0.001, 0.01, 0.1, 1, 10}` | Inner grouped CV |
| Decision Tree / Regressor | `max_depth ∈ {2, …, 8}`, `min_samples_leaf = 20` | Inner grouped CV |
| SVM | 24 settings: linear with `C ∈ {0.01, …, 3}` (6 values); RBF with `C ∈ {0.1, …, 30}` (6) × `γ ∈ {scale, 0.01, 0.03}`; Platt-scaled probabilities | Inner grouped CV; RBF chosen in 9 of 10 school-split folds; other grid sizes in `anupama_svm_tuning_check.ipynb` |
| Random Forest | Main: 300 trees, `class_weight = balanced`. Tuning grid (12 settings): `n_estimators ∈ {200, 400}`, `max_depth ∈ {None, 10}`, `min_samples_leaf ∈ {1, 2, 5}` | Main: fixed. Grid: mean PR-AUC across the 5 outer folds (optimistic, see Section 8) |
| XGBoost | Main: 300 trees, depth 3, learning rate 0.05, subsample 0.8, colsample 0.8. Tuning grid: `n_estimators ∈ {200, 400}`, `max_depth ∈ {2, 3}`, `learning_rate ∈ {0.03, 0.05}` | Main: fixed. Grid: mean PR-AUC across the 5 outer folds (optimistic, see Section 8) |
| kNN | `k ∈ [3, 101]` | Grouped validation split inside each training fold |
| MLP / MaskMLP | 3 × 64, Adam 1e-3, batch 64, 100 epochs, patience 15, 25 % masking | Fixed to the paper's architecture; early stopping on a grouped validation split |

Every neural-network setting is stored in the `config.json` of each run under `results/neural_network/`.

## 7. Results

### 7.1 All models on the 706 complete students

School-grouped 5-fold CV, mean over folds. Neural models: mean over 3 seeds × 5 folds.

| Model | Word ID Acc. | Word ID PR-AUC | Word Attack Acc. | Word Attack PR-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.640 | 0.683 | 0.611 | 0.694 |
| Lasso (L1) Logistic Regression | 0.640 | 0.692 | 0.606 | 0.686 |
| Ridge (L2) Logistic Regression | 0.637 | 0.683 | 0.613 | 0.693 |
| Linear Regression (gain → label) | 0.644 | 0.686 | 0.604 | 0.703 |
| Decision Tree | 0.636 | 0.649 | 0.558 | 0.624 |
| Decision Tree Regressor (gain → label) | 0.646 | 0.641 | 0.585 | 0.619 |
| SVM | 0.637 | 0.697 | 0.585 | 0.658 |
| Random Forest | 0.638 | 0.692 | 0.586 | 0.669 |
| XGBoost | 0.618 | 0.684 | 0.615 | 0.679 |
| Gaussian Naive Bayes | 0.627 | 0.643 | 0.593 | 0.666 |
| MLP (Mean) | 0.599 | 0.645 | 0.587 | 0.656 |
| MLP (Indicator) | 0.563 | 0.602 | 0.569 | 0.646 |
| MaskMLP | 0.565 | 0.610 | 0.592 | 0.646 |

Fold standard deviations are about 0.04–0.07 for accuracy and 0.04–0.11 for PR-AUC, so most differences between the top models are within noise. Full tables with SDs, precision, recall, ROC AUC and error metrics: `results/baseline_models_cv_summary.csv`, `results/random_forest_cv_summary.csv`, `results/xgboost_cv_summary.csv`, `results/naive_bayes_summary.csv`, `results/neural_network/report/sensitivity.csv`.

| ROC curves | Precision–recall curves |
|---|---|
| ![ROC curves](results/baseline_roc_curves.png) | ![PR curves](results/baseline_precision_recall_curves.png) |

### 7.2 Comparison with the paper's Table 1 (936 students, paper rule)

School-grouped split, all students. Ours: mean over 5 seeds × 5 folds. "Paper AUC" is reproduced by our **balanced accuracy**.

| Target | Model | Paper Acc. | Our Acc. | Gap | Paper "AUC" | Our balanced acc. | Paper rank | Our rank |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Word ID | Logistic Regression | 0.612 | 0.628 | +0.017 | 0.612 | 0.623 | 6 | 1 |
| Word ID | XGBoost | 0.650 | 0.599 | −0.051 | 0.652 | 0.595 | 5 | 2 |
| Word ID | MLP (Zeros) | 0.673 | 0.581 | −0.091 | 0.667 | 0.575 | 2 | 5 |
| Word ID | MLP (Mean) | 0.670 | 0.597 | −0.073 | 0.664 | 0.594 | 4 | 3 |
| Word ID | MLP (Indicator) | 0.671 | 0.583 | −0.088 | 0.661 | 0.577 | 3 | 4 |
| Word ID | MaskMLP | 0.673 | 0.571 | −0.101 | 0.669 | 0.569 | 1 | 6 |
| Word Attack | Logistic Regression | 0.592 | 0.563 | −0.029 | 0.559 | 0.536 | 6 | 5 |
| Word Attack | XGBoost | 0.609 | 0.579 | −0.030 | 0.582 | 0.562 | 5 | 1 |
| Word Attack | MLP (Zeros) | 0.654 | 0.567 | −0.087 | 0.630 | 0.520 | 3 | 4 |
| Word Attack | MLP (Mean) | 0.637 | 0.577 | −0.060 | 0.585 | 0.533 | 4 | 2 |
| Word Attack | MLP (Indicator) | 0.670 | 0.571 | −0.099 | 0.632 | 0.513 | 1 | 3 |
| Word Attack | MaskMLP | 0.670 | 0.561 | −0.108 | 0.655 | 0.504 | 2 | 6 |

Summary over all 8 Table 1 settings (2 splits × 2 targets × 2 subsets):

| Model family | Mean accuracy gap, all students | Mean accuracy gap, intervention group |
|---|---|---|
| Traditional (LR, XGBoost) | −0.018 (−0.051 to +0.020) | −0.022 |
| Neural (MLPs, MaskMLP) | −0.080 (−0.108 to −0.049) | −0.132 |

| Paper vs ours, all students | Paper vs ours, intervention group |
|---|---|
| ![Paper vs ours](results/neural_network/report/paper_vs_ours_all.png) | ![Paper vs ours, intervention](results/neural_network/report/paper_vs_ours_intervention.png) |

Full table (both splits, both subsets, PR-AUC, ranks): `results/neural_network/report/table1_comparison.csv`. Student-grouped results, seed robustness and paired win/loss counts: report Sections 4–5.

### 7.3 Other reproduced analyses

| Paper analysis | Our result | Reproduced? | Files |
|---|---|---|---|
| Feature importance (Fig. 4, Table 5) | Start-of-year score on the same skill is the top feature for XGBoost on both tasks (dropping it costs 0.053 / 0.028 accuracy) and for MaskMLP on Word ID | Yes | `results/neural_network/main/importance.csv`, `results/random_forest_feature_importance.csv` |
| Accuracy by progress (Fig. 2) | Higher for students with large gains (0.73–0.81) than for those who regressed (0.35–0.55) | Yes | `results/neural_network/main/figures/progress_breakdown_*.png` |
| AUC values | Equal to balanced accuracy in all 10 Table 5 rows checked | Definition matched | `results/neural_network/report/auc_interpretation.csv`, report Section 3.1 |
| MaskMLP vs MLP t-test (t = 3.876, p = 0.009) | None of 24 paired comparisons significant (smallest two-sided p = 0.060); the paper's p is one-sided | No | `results/neural_network/main/significance.csv` |
| t-SNE clusters (Fig. 3) | MaskMLP embeddings collapse; no clear clusters | No | `results/neural_network/main/figures/tsne_mlp_vs_maskmlp.png` |
| Loss ablation (Table 4) | 11 losses span 0.564–0.615 on Word ID (single seed); cosine ranks 8th, triplet 1st | Partly (within noise) | `results/neural_network/main/loss_ablation.csv` |

### 7.4 Extensions beyond the paper

**Hyperparameter tuning and feature-group ablation (Random Forest, XGBoost).** Tuned XGBoost reaches 0.656 accuracy / 0.712 PR-AUC on Word ID and 0.612 / 0.686 on Word Attack (`results/tuned_model_comparison.csv`; see the caveat in Section 8). Removing the **reading assessments** costs the most PR-AUC (−0.11 to −0.13 on Word ID); removing student or classroom features changes PR-AUC by about ±0.02 (`results/feature_group_ablation_results.csv`).

**Multicollinearity.** Every feature has VIF below 3.5 (highest `SAtoS` = 3.41), so linear coefficients can be read safely (`results/vif.csv`, `results/correlation_matrix.png`).

**Decision-tree overfitting.** With no leaf limit, training accuracy reaches 1.00 while test accuracy falls to 0.565 (Word ID) and 0.523 (Word Attack). With at least 20 students per leaf, test accuracy peaks at depth 2–3 (0.650 and 0.579), and the train–test gap exceeds 0.10 from depth 6 for Word ID and depth 4 for Word Attack (`results/decision_tree_overfitting/`).

**SVM tuning check.** Nine grid and random-search variants (2 to 150 settings) give Word Attack accuracy between 0.53 and 0.59; larger searches do not help and the biggest ones do worse, a sign of selection noise with small folds (`results/svm_tuning/`).

**t-SNE of the raw features.** Label agreement among the 10 nearest neighbours is 0.552 (Word ID) and 0.542 (Word Attack), against 0.504 and 0.516 by chance; the intervention group (`Tx`) separates almost perfectly (0.955), showing that t-SNE works but the growth labels are not separable (`results/tsne_by_label.png`, `results/tsne_neighbor_label_agreement.csv`).

**kNN** (936 students, seed 42). `kNN_raw` reaches 0.572 mean accuracy, 7th of 8 models. kNN on the pretrained MaskMLP embeddings is at chance (balanced accuracy 0.504), direct evidence that the collapsed embeddings no longer distinguish students (`results/knn_extension/`).

**Embedding collapse.** Embedding spread falls about 94 % after the first pretraining epoch and to about 0.00001 by epoch 100, in all 22 cosine runs. Contrastive and SimSiam-style losses keep the embeddings spread out (0.026–0.071) but give the same or lower MaskMLP accuracy (0.588 / 0.583 vs 0.587). Shorter pretraining (5 epochs) gives 0.593, still below the best plain MLP (`results/neural_network/report/collapse.csv`, report Sections 3.4 and 3.6).

**Robustness to missing data and scarce labels.** Balanced accuracy, all students, 3 seeds × 2 splits × 2 targets × 5 folds (0.50 = chance):

| Scenario | Logistic Regression | XGBoost | MLP (Mean) | MaskMLP | Best MaskMLP variant |
|---|---:|---:|---:|---:|---:|
| Complete data | 0.593 | 0.589 | 0.574 | 0.556 | 0.556 |
| 50 % of values hidden | 0.524 | 0.526 | 0.538 | 0.506 | 0.513 |
| 2 tests missing | 0.565 | 0.535 | 0.553 | 0.504 | 0.512 |
| 10 % of labels | 0.556 | 0.545 | 0.505 | 0.501 | 0.504 |

No MaskMLP variant is best in any scenario, including the ones it was designed for (`results/robustness_extension/`, report Section 10).

## 8. Critical analysis and discussion

### Why our neural results differ from the paper

The authors' code is not public, so these explanations cannot be confirmed. In order of the evidence we have:

1. **Checkpoint selection.** The paper does not describe a validation set. Selecting each neural model's epoch on the test fold lifts every neural model by 0.050–0.061 and shrinks the mean gap to the paper from −0.080 to −0.025, while the traditional models (which have no epochs) are unchanged. This is consistent with the pattern we see (traditional models reproduce, neural ones do not), but it is a sensitivity check, not evidence of how the authors chose their checkpoints.
2. **Less training data for the neural models.** Our early stopping holds back 20 % of each training fold, so the neural models train on about 600 students per fold against about 750 for the traditional models.
3. **Very small labelled set.** With 936 (or 706) students and 16 features, a 3 × 64 MLP has far more parameters than the data can support, and the high fold variance makes small differences unreliable.
4. **Pretraining gives no benefit.** Cosine pretraining collapses, and avoiding the collapse does not help, which suggests fine-tuning largely overrides whatever the encoder learned.
5. **Unreported details.** Scaling, learning rate, batch size, number of epochs and checkpoint rule are not given in the paper; ours are documented and configurable.

The paper's own MaskMLP margin over the best plain MLP is small on all students (±0.003 accuracy), and its reported p = 0.009 is a one-sided test. Our failure to reproduce MaskMLP's advantage does not show the published result is wrong; it shows the result did not appear under our documented implementation.

### Limitations and sources of error

- **Small sample and high variance.** Fold SDs of 0.04–0.10 are as large as most differences between models. Five school-grouped folds of about 140 students each make every estimate noisy.
- **Optimistic tuned Random Forest / XGBoost.** Their best settings are chosen by mean PR-AUC on the same five folds used to report results (no nested CV), so the tuned numbers in Section 7.4 are optimistically biased. The untuned results in Section 7.1 are the fair comparison. The baseline, SVM and LR models choose settings inside the training folds only.
- **Possible leakage in the paper's features.** Three of the paper's 16 features (`grp_rate`, `rcmistot`, `gnrl_fid`) describe instruction measured during the school year, so they are not strictly available in the fall. We keep them to match the paper; the feature-group ablation shows removing all classroom features changes PR-AUC by only about ±0.02.
- **Label noise near the threshold.** The binary label splits a continuous gain at the control-group mean, so students just above and below it are nearly identical but labelled differently. The regression baselines (predict gain, then threshold) perform the same as classifiers, which is consistent with this.
- **Transductive pretraining.** The default pretraining sees test students' inputs, as in the paper. Training-only pretraining gives the same MaskMLP accuracy (0.585 vs 0.583), so this does not change the conclusions.
- **Single-seed analyses.** The loss ablation, feature importance, checkpoint diagnostic, pretraining-length runs and kNN extension use one seed.
- **Different rows across members.** The 706-row results (Section 7.1) and the 936-row neural reproduction (Section 7.2) use different students, so numbers across the two tables should not be compared directly; the neural code re-runs LR and XGBoost on its own rows for a fair comparison.
- **Software versions.** `requirements.txt` sets minimum versions. An earlier run with older packages gave accuracies within about 0.015 and the same conclusions.

### Meaningful observations

- **Model complexity does not pay off here.** Thirteen models from Naive Bayes to MaskMLP land in a narrow band. The t-SNE neighbour analysis shows why: the fall features carry limited information about spring growth.
- **Reading assessments carry almost all the signal.** Dropping them costs far more than dropping student or classroom features, and the fall score on the same skill is the single most useful feature.
- **Mid-year scores would help a lot.** Adding winter fluency scores raises Logistic Regression ROC AUC by about 0.11–0.13 on the Woodcock targets (`data/processed/README.md`), which suggests a two-stage screening approach (fall, then winter) is more useful in practice than a single fall prediction.
- **The paper's metric naming matters.** The paper's "AUC" values match balanced accuracy, which is also what ROC AUC gives on 0/1 predictions; comparing our PR-AUC with it would have suggested a large false gap.
- **Use as decision support only.** At about 0.60–0.65 accuracy these models should help teachers prioritise, not replace professional judgement or formal assessment.

## 9. Reproducing the results

### Environment

- Python 3.9+ (results were produced with the Google Colab CPU runtime; an older local run used Python 3.9.12).
- Clone the repository and install the dependencies (minimum versions; Colab already has them):

```bash
git clone https://github.com/meghagangal362015/cmpe257-early-reading-prediction.git
cd cmpe257-early-reading-prediction
pip install -r requirements.txt
pip install jupyter
```

### Data

All data needed to reproduce the results is included, so no download is required:

- `data/` holds the three original ECRI files (`ECRIDataSet.csv`, `ECRIRawData.csv` and `MetaData.csv`), unmodified copies from [ecri-data/ECRI-Dataset](https://github.com/ecri-data/ECRI-Dataset/tree/main/ECRI). The `anupama_*` notebooks and the neural-network, kNN and robustness scripts read them.
- `data/processed/` holds the files we derived from them, which the `megha_*` notebooks read. To rebuild `ecri_combined.csv` and the train/validation/test files:

```bash
python src/build_dataset.py
```

### Traditional models (706 complete students)

Run notebooks from the `notebooks/` folder; outputs go to `results/`.

1. `megha_paper_preprocessing.ipynb` → `data/processed/paper_complete_706.csv` (already tracked).
2. `anupama_data_collinearity.ipynb` → label check, correlation matrix, VIF.
3. Model notebooks, in any order:
   - `anupama_logistic_regression_cv`, `anupama_logistic_regression_tuned_cv`, `anupama_linear_regression_cv`
   - `anupama_decision_tree_cv`, `anupama_decision_tree_regressor_cv`, `anupama_decision_tree_overfitting`
   - `anupama_lasso_logistic_regression_cv`, `anupama_ridge_logistic_regression_cv` (run after Lasso), `anupama_svm_cv`, `anupama_svm_tuning_check`
   - `megha_random_forest_cv`, `megha_xgboost_cv`, `megha_naive_bayes_cv`, `megha_model_tuning_ablation`
4. Comparison notebooks (read the saved results): `megha_model_comparison.ipynb`, then `anupama_baseline_evaluation.ipynb`.
5. `anupama_tsne.ipynb` → t-SNE figures.

**Note on the `megha_*` notebooks:** they were written for Colab. Their first cell clones the repository, and all their paths are relative to the repository root.

- **Locally:** replace the contents of the first cell with `%cd ..`, so the notebook runs from the repository root. Skip the last cell of `megha_random_forest_cv` and `megha_xgboost_cv`, which only downloads files from Colab.
- **On Colab:** change the branch in the first cell to `main` (`git clone -b main ...`). The branches named there are old, and `megha-model-extension` no longer exists.

The `*_preliminary.ipynb` notebooks are early experiments on a fixed 70/15/15 split and are not part of the reported results.

### Neural networks, kNN and robustness (936 students)

The reported runs were made on Google Colab's CPU runtime with `notebooks/Supriya_Neural_Network.ipynb`, which runs all 28 runs, the kNN extension and the report tables (about 3–3.5 hours).

**On Colab** (recommended for the full set of runs):

1. Open `notebooks/Supriya_Neural_Network.ipynb` in Colab and run Section 1 (mounts Google Drive, where results are saved) and Section 2 (downloads the ECRI data).
2. Upload the four `notebooks/Supriya_*.py` files into the `notebooks/` folder that Section 2 creates.
3. Run the remaining sections in order. Finished runs are skipped if the session restarts.

**Locally**, run the commands below from the repository root.

```bash
# Primary reproduction + feature importance + loss ablation
python notebooks/Supriya_Neural_network_implementation.py --dataset data/ECRIDataSet.csv --raw-dataset data/ECRIRawData.csv --output-dir results/neural_network/main --importance --loss-ablation
```

```bash
# Quick smoke test (reduced epochs, one split and target; delete smoke_check/ afterwards)
python notebooks/Supriya_Neural_network_implementation.py --dataset data/ECRIDataSet.csv --raw-dataset data/ECRIRawData.csv --output-dir smoke_check --models neural --group school --target RMwidRS_target --epochs 3 --pretrain-epochs 2 --no-tsne
```

```bash
# Paper comparison, sensitivity, robustness and collapse tables (works on any subset of runs)
python notebooks/Supriya_Neural_network_report.py --outputs results/neural_network
```

```bash
# Extension: kNN on the same folds (needs results/neural_network/main)
python notebooks/Supriya_kNN_extension.py --raw-dataset data/ECRIRawData.csv
```

```bash
# Extension: missing inputs, missing tests and scarce labels (3 seeds)
python notebooks/Supriya_robustness_extension.py --raw-dataset data/ECRIRawData.csv
```

The commands for the seed, pretraining-scope, evaluation-row, collapse, pretraining-length and checkpoint-selection runs are in report Section 8. Run `python notebooks/Supriya_Neural_network_implementation.py --help` for all options.

**Key options** (all documented in `--help`):

| Option | Default | Meaning |
|---|---|---|
| `--eval-rows` | `assessments` | `assessments` = paper rule (936), `all` = 946, `complete` = 706 |
| `--pretrain-scope` | `all` | `all` = paper (transductive), `train` = training students only |
| `--pretrain-loss` | `cosine` | Any of the paper's 11 losses or combinations; `simsiam` is our extension |
| `--mask-mode` | `exact` | `exact` = 25 % of observed features; `bernoulli` = each feature with p = 0.25 |
| `--select-on-test` | off | Diagnostic only: picks epochs on test labels |
| `--models` | all | `neural` to skip the LR / XGBoost reference |

**Data checks built into the code.** With `--raw-dataset`, the unfiltered pretraining pool is rebuilt from `ECRIRawData.csv` and checked cell by cell against `ECRIDataSet.csv`, and the labels are rebuilt from raw scores and compared with the released ones; both results are saved to `raw_verification.json`. If the check fails, the script falls back to `ECRIDataSet.csv`.

**Outputs kept in Git** (about 12 MB): for each of the 28 runs, `config.json`, `results.csv`, `significance.csv`, `pretrain_log.csv` and `progress_breakdown.csv`, plus `main/figures/` and `report/`. Per-student `predictions.csv` / `folds.csv` (about 68 MB) and per-run figure copies are left out and are regenerated by the commands above.

On Windows, keep the folder path short; paths over 260 characters make figure saving fail.

### Running the interactive demo

**Live demo:** <https://ragwort15.github.io/cmpe257-early-reading-prediction/reports/Demo.html>

The demo shown at the presentation is [`reports/Demo.html`](reports/Demo.html). It is a single self-contained HTML file: the data, model outputs and charts are all inside it, so it needs no Python, no install and no server.

Its source code is in [`demo/`](demo/README.md): `index.html` (page structure), `css/` (styles), `js/app.js` (charts, explorers and the student screener) and `js/data.js` (the results the page shows). `python demo/build.py` combines them into `reports/Demo.html`; the build reproduces the presented file exactly. `demo/index.html` also runs directly in a browser.

1. Clone or download the repository:

   ```bash
   git clone https://github.com/meghagangal362015/cmpe257-early-reading-prediction.git
   ```

2. Open `reports/Demo.html` in any modern browser (Chrome, Firefox, Safari or Edge), for example by double-clicking it, or from a terminal:

   ```bash
   open reports/Demo.html        # macOS
   xdg-open reports/Demo.html    # Linux
   start reports\Demo.html       # Windows
   ```

It works offline; only the web fonts are loaded from Google Fonts, and the page falls back to system fonts without them. The same page is hosted at <https://ragwort15.github.io/cmpe257-early-reading-prediction/reports/Demo.html> (the link on the last slide).

| Tab | What it shows |
|---|---|
| Paper vs ours | Our results next to the paper's Table 1 |
| Predict a student | Enter a student's fall Word Identification and Word Attack scores and see each model's prediction, best model first |
| ECRI dataset | The students, schools and features, how the labels are made, and views of the 16 features (covariance matrix, t-SNE map, multicollinearity) |
| Models | Each model's results on the same 706 students and school folds, with controls for its settings that show the gap between training and test accuracy |
| Extended models | The tuning and extension studies, including SVM grid search and the MaskMLP diagnostics |

## 10. Repository structure

```text
cmpe257-early-reading-prediction/
├── README.md
├── requirements.txt
├── 257-01 Final Presentation-Submission.pdf
├── CMPE-257-01_Project-Proposal.pdf
├── demo/                            # interactive demo source (see demo/README.md)
│   ├── index.html, css/, js/        # page, styles, app logic and data
│   └── build.py                     # builds reports/Demo.html
├── src/
│   └── build_dataset.py             # raw ECRI CSVs -> data/processed/ecri_combined.csv
├── data/
│   ├── ECRIDataSet.csv              # original ECRI file: filtered dataset
│   ├── ECRIRawData.csv              # original ECRI file: raw scores, all students
│   ├── MetaData.csv                 # original ECRI file: school-level information
│   └── processed/                   # datasets derived from the three files above
│       ├── README.md                # column guide and leakage rules
│       ├── ecri_combined.csv        # 5,679 students, 46 columns
│       ├── paper_complete_706.csv   # 706 complete students, 16 paper features
│       └── train/validation/test.csv  # preliminary 70/15/15 school split
├── notebooks/
│   ├── anupama_*.ipynb              # baselines, Lasso/Ridge/SVM, VIF, t-SNE, evaluation
│   ├── megha_*.ipynb                # preprocessing, Random Forest, XGBoost, Naive Bayes, tuning, ablation
│   ├── Supriya_Neural_network_implementation.py   # MLP / MaskMLP experiments (CLI)
│   ├── Supriya_Neural_network_report.py           # paper comparison and summary tables
│   ├── Supriya_kNN_extension.py
│   ├── Supriya_robustness_extension.py
│   └── Supriya_Neural_Network.ipynb               # Colab driver for all neural runs
├── reports/
│   ├── Supriya_Neural_Network_REPORT.md   # full neural-network reproduction report
│   ├── dataset_summary.md                 # combined-dataset notes
│   └── Demo.html                          # interactive demo (single file, built from demo/)
└── results/
    ├── *.csv, *.png                 # traditional-model results and figures
    ├── decision_tree_overfitting/
    ├── svm_tuning/
    ├── knn_extension/
    ├── robustness_extension/
    └── neural_network/              # 28 runs: main, seeds, train, all946, complete, contrastive,
                                     # simsiam, pretrain_epochs, diagnostic_test_selection, report
```

## 11. Team and contributions

| Team member | Responsibility |
|---|---|
| Anupama Singh | Baseline models (Logistic Regression, Linear Regression, Decision Tree, Decision Tree Regressor); extensions (tuned, Lasso and Ridge Logistic Regression, SVM and SVM tuning check); combined dataset build (`src/build_dataset.py`); multicollinearity check, decision-tree overfitting analysis, baseline evaluation and t-SNE; interactive demo (`reports/Demo.html`, source in `demo/`) |
| Megha Gangal | Prepared the complete-data subset for the traditional-model experiments (706 labeled students and 16 input features); implemented and evaluated Random Forest, XGBoost, and Gaussian Naive Bayes using five-fold cross-validation grouped by school; performed hyperparameter tuning, feature-group ablation, permutation-based feature-importance analysis, model comparison, and interpretation of the experimental results. |
| Supriya Kavitha Venkatesan | MLP (Zeros, Mean, Indicator) and MaskMLP reimplementation with pretraining on all 6,916 students; Table 1 reproduction on the paper's 936 students; progress, t-SNE, feature-importance and loss-ablation analyses; checks of the AUC metric, pretraining scope, evaluation rows, embedding collapse and checkpoint selection; kNN and robustness extensions |

All members contributed to preprocessing decisions, documentation, the final presentation and review.

## 12. Citation and license

Shangguan, Z., Huang, Z., Ohn-Bar, E., Ozernov-Palchik, O., Kosty, D., Stoolmiller, M., & Fien, H. (2024). *Scalable Early Childhood Reading Performance Prediction.* NeurIPS Datasets and Benchmarks Track.

The [ECRI dataset](https://github.com/ecri-data/ECRI-Dataset) is the work of the authors above, licensed [CC BY-NC-SA 4.0](http://creativecommons.org/licenses/by-nc-sa/4.0/). The original files in `data/` are included unmodified, and the derived files in `data/processed/` are shared under the same license. This project is coursework for CMPE 257 (Machine Learning) at San José State University.
