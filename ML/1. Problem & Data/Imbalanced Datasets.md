# Imbalanced Datasets
Part of [[Mindmap]]

Class imbalance occurs when one class (the majority class) vastly outnumbers other classes (the minority class) in the dataset. Common examples include fraud detection (99.5% legitimate, 0.5% fraud) and disease diagnosis (98% healthy, 2% ill).

---

### 1. The Accuracy Paradox

If a dataset contains 99% negative cases and 1% positive cases, a naive model that always predicts "negative" achieves **99% accuracy**, yet is completely useless.

**Rule:** Never evaluate an imbalanced model using standard accuracy. Always evaluate using:
- **Confusion Matrix**: inspect False Positives and False Negatives.
- **Precision**: out of all samples predicted positive, how many were actually positive?
- **Recall**: out of all actual positive samples, how many did the model catch?
- **F1-Score**: harmonic mean of Precision and Recall.
- **Precision-Recall AUC (PR-AUC)**: better than ROC-AUC when positive cases are very rare.
(See full metric details in [[Evaluation]]).

---

### 2. Techniques to Handle Imbalanced Datasets

#### 1. Cost-Sensitive Learning / Class Weighting (in [[Loss Functions]])
- Instead of treating every misclassification equally, assign a higher penalty weight to errors made on the minority class.
- For example, if Class 1 appears 10 times less frequently than Class 0, multiply its cross-entropy loss by $w_1 = 10$ (with $w_0 = 1$):
  $$\mathcal{L} = - \left( w_1 \cdot y \log(\hat{p}) + w_0 \cdot (1 - y) \log(1 - \hat{p}) \right)$$
- This forces the optimizer to update weights aggressively whenever it misclassifies a minority sample.
- **Focal Loss**: An advanced variation of cross-entropy that down-weights the loss assigned to easy, well-classified majority examples and focuses training on hard minority examples.

#### 2. Resampling Techniques (Data-Level)

- **Oversampling the Minority Class**:
  - *Random Oversampling*: Duplicate random minority examples until classes are balanced. (Risk: can cause overfitting to duplicated samples).
  - *Synthetic Oversampling (SMOTE - Synthetic Minority Over-sampling Technique)*: Creates new synthetic examples by interpolating between neighboring minority feature vectors in feature space, rather than simply copying points.
- **Undersampling the Majority Class**:
  - *Random Undersampling*: Randomly remove majority class samples until balance is reached. (Risk: discards potentially useful information).
  - *Tomek Links / NearMiss*: Strategically removes majority samples that are closest to minority samples to clarify the decision boundary.

#### 3. Threshold Tuning
- By default, binary classification algorithms use a decision threshold of **0.5** (if $\hat{p} \ge 0.5 \Rightarrow \text{Class 1}$).
- For imbalanced tasks where missing a positive case has a high cost (e.g. disease screening), lower the threshold to **0.2** or **0.3** to increase **Recall** and catch more true positive cases.

---

### 3. Counterfactual Augmentation (Feature / History Masking)

When one regime is abundant (e.g., warm-start / repeat interactions) and another is scarce (e.g., cold-start / novel discovery), randomly masking dominant historical/shortcut features while keeping $y$ forces shared representations to extract transferable signal—see full details and calibration caveats in [[Data Augmentation#3. Counterfactual Augmentation (Feature / History Masking)|Data Augmentation]] and [[Recommendation Systems#Repeat-vs-Unseen Imbalance & Shortcut Collapse]].

---

### Related Notes
- [[Data Augmentation]]
- [[Overfitting and Generalization]]
- [[Labeling]]
- [[Evaluation]]
- [[Loss Functions]]
- [[Recommendation Systems]]
