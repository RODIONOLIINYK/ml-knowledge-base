# Model Evaluation
Part of [[Mindmap]]

Model evaluation measures generalization performance, diagnoses failure patterns, and benchmarks models against baseline heuristics.

---

### Regression Metrics

1. **MSE** - Mean Squared Error, calculates mean of squared prediction errors across the evaluation set. Punishes large errors heavily due to squaring.
$$\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$

2. **MAE** - Mean Absolute Error, calculates mean of absolute prediction errors across the evaluation set. Treats all errors linearly and is more robust to outliers.
$$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|$$

3. **RMSE** - Root Mean Squared Error, square root of MSE. Brings the error scale back to the original units of the target variable.
$$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2}$$

4. **R2 score** - shows how much better or worse a model is compared to just predicting the mean value ($\bar{y}$) across all samples. 1 is a perfect model, 0 means it performs the same as the mean baseline, and it can be negative if the model is worse than the baseline.
$$R^2 = 1 - \frac{\sum_{i=1}^{N} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{N} (y_i - \bar{y})^2}$$

---

### Classification Metrics

1. **Accuracy** - how many instances were correctly classified out of all given to the model. Can be deceptive if dataset is imbalanced.
$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

- Class-specific metrics (natively binary, but extended to multiclass via averaging):

2. **Precision** - percentage of positive predictions made by the model that were actually correct (True Positives). Focuses on **False Positives** (cases where the model predicted positive, but was wrong). Shows how reliable the model is when it predicts the positive class.
$$\text{Precision} = \frac{TP}{TP + FP}$$

3. **Recall (sensitivity)** - percentage of actual positives from the dataset that the model managed to find (True Positives). Focuses on **False Negatives** (positives the model missed / predicted negative). Shows how thorough the model is at catching positive cases.
$$\text{Recall} = \frac{TP}{TP + FN}$$

*(Note: **Specificity** is the negative counterpart to sensitivity: percentage of actual negatives correctly identified as negative: $\text{Specificity} = \frac{TN}{TN + FP}$)*

4. **F1 score** - harmonic mean of Precision and Recall. Balances both when you care about False Positives and False Negatives equally. **The higher the value (closer to 1), the better the model performs.**
$$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2TP}{2TP + FP + FN}$$

5. **PR curve & PR-AUC (Precision-Recall Area Under Curve)** - plots **Precision** (y-axis) against **Recall** (x-axis) across different probability thresholds. Best for **heavily imbalanced datasets** (see [[Imbalanced Datasets]]) where positive instances are rare (e.g. fraud detection), because it ignores True Negatives and focuses on minority-class performance.
   - **PR-AUC / Average Precision (AP)**: summarizes the PR curve into a single scalar in $[0, 1]$. Scikit-learn's `average_precision_score` computes the weighted mean of precisions at each threshold, weighted by the increase in recall from the previous threshold (exact step-function area, avoiding optimistic linear interpolation):
     $$\text{AP} = \sum_{n} (R_n - R_{n-1}) P_n$$
   - **Random baseline**: equals the **positive class prevalence** $\frac{P}{P + N}$ (e.g., $0.01$ if $1\%$ of samples are positive), rather than a fixed $0.5$.

6. **ROC curve & ROC-AUC (Receiver Operating Characteristic - Area Under Curve)** - plots **True Positive Rate (Recall)** on y-axis against **False Positive Rate ($1 - \text{Specificity}$)** on x-axis across various thresholds. Best when classes are roughly balanced; can appear overly optimistic under severe class imbalance because a large $TN$ pool keeps $\text{FPR}$ small even when $FP$ is large.
   $$\text{TPR} = \frac{TP}{TP + FN}, \qquad \text{FPR} = \frac{FP}{FP + TN} = 1 - \text{Specificity}$$
   - **ROC-AUC**: measures threshold-independent ranking/discrimination quality in $[0, 1]$ ($0.5$ is random guessing regardless of class balance, $1.0$ is perfect). Equivalently, it is the probability that a randomly chosen positive instance is scored higher than a randomly chosen negative instance:
     $$\text{ROC-AUC} = P(\hat{y}^+ > \hat{y}^-) = \int_0^1 \text{TPR}(\text{FPR}^{-1}(x)) \, dx$$

7. **Cross-entropy (Log Loss)** - measures the error between predicted probabilities and actual classes. Heavily penalizes confident wrong predictions (e.g. predicting $0.99$ for class 0 when true label is 1).
$$\text{Binary: } L = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \ln(p_i) + (1 - y_i) \ln(1 - p_i) \right]$$
$$\text{Multi-class: } L = -\frac{1}{N} \sum_{i=1}^{N} \sum_{c=1}^{C} y_{i,c} \ln(p_{i,c})$$

---

### Evaluation Strategy & Split Hygiene

- **Data Splitting & Cross-Validation**:
  - **Train Set**: Fits model parameters.
  - **Validation Set**: Tunes hyperparameters and guides architecture decisions; model iteratively overfits this set over time.
  - **Test Set**: Completely untouched during training and tuning; provides an unbiased estimate of generalization.
  - **K-Fold Cross-Validation**: Rotates validation folds to provide low-variance performance estimates on small datasets (see [[Overfitting and Generalization]]).

- **Production Drift & Continuous Evaluation**:
  - In dynamic environments where real-world distributions shift over time (concept drift / covariate shift), static evaluation degrades. Production requires automated performance monitoring and continuous retraining pipelines (see [[MLOps]]).

- **Specialized Evaluation**:
  - Vision & Spatial Diagnostics: [[CNN Models Evaluation]] (Grad-CAM heatmaps, confusion matrix error slicing).
