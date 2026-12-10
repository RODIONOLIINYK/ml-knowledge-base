# Problem Formulation and Goal Discovery
Part of [[Mindmap]]

**Discovering and formulating the true goal is the single most important step in ML.** Before choosing architectures, features, or hyperparameters, thoroughly understand what the model actually needs to achieve in the real world.

---

### 1. Goal Discovery & Objective Alignment

- **Problem Formulation**: Translate the real-world objective into the right mathematical task (classification vs. regression vs. ranking vs. retrieval), target granularity (see [[Labeling#3. Target Granularity & Hierarchical Decomposition|Target Granularity]]), [[Loss Functions#4. Loss Design Principles & Multi-Term Agreement|loss function]], and [[Evaluation|evaluation metric]].
- **Goodhart's Law & Objective Alignment**: *"When a measure becomes a target, it ceases to be a good measure."* Models optimize the literal mathematical proxy, not unspoken human intent—misalignment between the training objective and the true downstream goal causes specification gaming that no larger model can fix.

---

### 2. Irreducible Error & Baselines

Before training anything, establish what performance is theoretically achievable and what a simple baseline gets:

- **Irreducible error (Bayes error)**: Research the best theoretical error rate for the task. If human experts make a ~2% error diagnosing medical images, expecting 0.1% error usually indicates data leakage or severe overfitting to noise.
- **Set a baseline**: Always benchmark a simple baseline before training deep models:
  - A trivial heuristic (e.g., always predict the majority class or mean).
  - A simple model (Linear/Logistic Regression, shallow decision tree).
  - Published benchmark results on the same task.
- **Underfitting check**: If training performance is worse than the baseline, the model is severely underfitting (see [[Training and Debugging Strategy]]).

---

### 3. Where the Biggest Accuracy Gains Come From

Prioritize engineering effort by expected ROI:

1. **Goal & [[Loss Functions#4. Loss Design Principles & Multi-Term Agreement|Loss Alignment]]**: Fixing a misaligned target or loss changes *what* the model optimizes for at the root.
2. **Data Quality & Quantity (Data-Centric AI)**: Fixing mislabeled samples ([[Labeling#Finding Mislabeling in Datasets & High-Loss Inspection|High-Loss Inspection]]), removing leakage, standardizing edge cases, and collecting targeted data for failing slices—a stronger model cannot fix systematic label noise.
3. **[[Architectures#Architecture Bottlenecks Audit|Architecture Bottleneck Removal]] & Model-Family Selection**: Step-function gains when the current model has an **information bottleneck**, **wrong inductive bias**, or insufficient capacity (e.g., Linear $\to$ GBDT on tabular, MLP $\to$ CNN/ViT on images, Bi-Encoder $\to$ Cross-Encoder for reranking). Swapping similar backbones on noisy data rarely beats fixing the data.
4. **[[Data Preparation and Feature Engineering#Feature Extraction vs. Feature Engineering|Feature Engineering]] (Domain Clues)**: Constructing explicit domain features or multi-view signals often beats pure hyperparameter tuning.
5. **[[Hyperparameter Tuning]] & [[Ensemble Methods|Ensembling]]**: Incremental gains (+1–3%) once goal, data, and architecture are solid.

---

### Related Notes
- [[Data Preparation and Feature Engineering]]
- [[Labeling]]
- [[Loss Functions]]
- [[Architectures]]
- [[Training and Debugging Strategy]]
