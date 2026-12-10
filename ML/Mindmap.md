# Machine Learning Mindmap (Map of Content)

Central index organized in **ML lifecycle order**—mirrors the vault folders for fast lookup.

---

### 1. Problem & Data
- [[Problem Formulation and Goal Discovery]] — Goal discovery, Goodhart's Law, Bayes error, baselines, and biggest accuracy gains.
- [[Data Preparation and Feature Engineering]] — Feature space, preprocessing, 4-step outlier framework, pipeline bugs, and feature engineering.
- [[Labeling]] — Labeling paradigms, high-loss mislabeling inspection, target leakage, and target granularity / hierarchical decomposition.
- [[Data Augmentation]] — Input-space transforms, multi-horizon/auxiliary targets, counterfactual feature/history masking, and synthetic data.
- [[Imbalanced Datasets]] — Accuracy paradox, class weighting, resampling (SMOTE), and threshold tuning.

---

### 2. Core Mechanics
- [[Activation Functions]] — Sigmoid, Tanh, ReLU, LeakyReLU, GELU, and Softmax.
- [[Loss Functions]] — Regression, classification, metric losses, loss design principles, and multi-term zero-loss agreement.
- [[Optimization]] — GD, Momentum, AdamW, Muon, gradient pathologies (vanishing/exploding/shattered), and stabilization mechanisms.
- [[Embeddings and Metric Learning]] — Contrastive, Triplet, InfoNCE, ArcFace, BYOL/DINO, Bi-Encoder vs. Cross-Encoder, and residual feature injection.
- [[FiLM]] — Feature-wise Linear Modulation ($\gamma \odot F + \beta$), concatenation equivalence, zero-init (`1 + Δγ`), AdaGN, and AdaLN-Zero.
- [[Unsupervised Learning]] — Self-supervised masking across text, image, audio, and tabular modalities.

---

### 3. Architectures
- [[Architectures]] — Taxonomy, **architecture bottlenecks audit**, pretrained model inspection, and DL vs. decision trees.
- **Classical Models**:
  - [[Classifiers]] — Generative (LDA, QDA, Naive Bayes) vs. Discriminative (Logistic, SVM, CRF).
  - [[Regression Models]] — OLS, Polynomial, Ridge, Lasso, ElasticNet.
- **[[Deep Learning]]**:
  - Foundations: [[ANN]] (Perceptrons, MLPs).
  - Spatial / Vision: [[CNNs]] (Kernels, locality, receptive fields, pooling).
  - Sequential / Recurrent: [[RNNs]] $\to$ [[LSTM]] $\to$ [[GRU]].
  - Attention / Foundation: [[Transformers]] $\to$ [[BERT]].

---

### 4. Training & Generalization
- [[Training and Debugging Strategy]] — 20/80 rule, overfit single batch, strict underfitting $\to$ overfitting order, and incremental complexity.
- [[Overfitting and Generalization]] — Bias-variance actions, regularization, Batch/Layer Norm, early stopping, and Deep Double Descent.
- [[Shortcut Learning]] — Law of least effort, counterfactuals, hard negative mining, Group DRO, and OOD audits.
- [[Hyperparameter Tuning]] — Sensitivity table and search methods (coarse-to-fine, random, Bayesian).
- [[Ensemble Methods]] — Bagging, Boosting, Stacking, and DL production trade-offs.

---

### 5. Evaluation & Production
- [[Evaluation]] — Regression & classification metrics (PR-AUC, ROC-AUC, Log Loss) and split hygiene.
- [[Error Analysis and Distribution Shift]] — Manual error table, Train-Val vs. Test-Val shift, Domain Adaptation, and embedding cluster audits.
- [[CNN Models Evaluation]] — Confusion matrix slicing, Grad-CAM saliency, and targeted visual interventions.
- [[MLOps]] — Continuous retraining orchestration (Airflow, Dagster) and Feature Stores (point-in-time correctness).

---

### 6. Applied Systems
- [[Recommendation Systems]] — 4-stage funnel (Retrieval, Filtering, Heavy Ranking with Cross-Attention, Listwise Re-ranking), Zero-ML feature screening, and Repeat-vs-Unseen collapse.
