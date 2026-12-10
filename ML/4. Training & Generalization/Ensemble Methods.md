# Ensemble Methods
Part of [[Mindmap]]

**Ensembling** combines predictions from multiple individual models (**base learners**) to achieve better generalization than any single model alone.

### Why Ensembles Work: Bias-Variance Decomposition

For a regression target $y = f(x) + \epsilon$ with irreducible noise $\text{Var}(\epsilon) = \sigma^2$, expected MSE decomposes into:

$$\text{MSE}(\hat{f}(x)) = \underbrace{\left(\mathbb{E}[\hat{f}(x)] - f(x)\right)^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}\left[\left(\hat{f}(x) - \mathbb{E}[\hat{f}(x)]\right)^2\right]}_{\text{Variance}} + \underbrace{\sigma^2}_{\text{Irreducible Error}}$$

Different ensemble strategies target different parts of this decomposition:

| Method | Training Style | Primary Target | Core Mechanism | Examples |
| :--- | :--- | :--- | :--- | :--- |
| **Bagging** | Parallel (independent) | **Variance reduction** | Bootstrapped data + feature subsampling + averaging/voting | Random Forest, ExtraTrees |
| **Boosting** | Sequential (iterative) | **Bias reduction** | Each weak learner fits the residuals / negative gradients of prior models | XGBoost, LightGBM, CatBoost, AdaBoost |
| **Stacking** | Hierarchical (2-level) | **Bias & Variance** | Meta-learner trained on out-of-fold predictions of diverse base models | Level-0 (GBDT + NN + Linear) $\to$ Level-1 (Ridge/Logistic) |
| **Averaging / Voting** | Parallel (diverse models) | **Variance reduction** | Soft voting (averaging probabilities/logits) or hard voting across models | Multi-seed / multi-architecture DL ensembles |

---

### 1. Bagging (Bootstrap Aggregating)

Trains $B$ base learners **in parallel** on random subsets sampled **with replacement** (bootstrap samples), then averages their predictions:

$$\hat{f}_{\text{bag}}(x) = \frac{1}{B} \sum_{b=1}^{B} f_b(x)$$

If each base learner has variance $\sigma^2$ and pairwise correlation $\rho$, the ensemble variance is:

$$\text{Var}\!\left(\hat{f}_{\text{bag}}(x)\right) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2$$

- As $B$ grows, the second term $\frac{1 - \rho}{B}\sigma^2 \to 0$, leaving only $\rho\sigma^2$.
- **Why diversity matters:** Lowering pairwise correlation $\rho$ (e.g. Random Forests also sample a random subset of features at each split) directly shrinks ensemble variance **without increasing bias**.
- Best suited for **high-variance, low-bias** base learners (e.g. deep unpruned decision trees). See [[Overfitting and Generalization]].

---

### 2. Boosting

Trains weak learners **sequentially**, where each new learner $h_m(x)$ corrects errors made by the current ensemble $F_{m-1}(x)$:

$$F_m(x) = F_{m-1}(x) + \nu \, h_m(x)$$

*(where $\nu \in (0, 1]$ is the learning rate / shrinkage factor).*

In **Gradient Boosting**, $h_m(x)$ is fitted to the **pseudo-residuals** (negative gradient of the loss $L$ with respect to current predictions):

$$r_{im} = -\left[ \frac{\partial L(y_i, F(x_i))}{\partial F(x_i)} \right]_{F(x) = F_{m-1}(x)}$$

- **Primary effect:** Drives down **bias** by iteratively carving out complex decision boundaries.
- **Regularization:** Small $\nu$, shallow trees (`max_depth`), row/column subsampling, and early stopping prevent boosting from overfitting.

---

### 3. Stacking (Stacked Generalization)

Combines **heterogeneous** model families (e.g. GBDT + Neural Network + SVM) using a **Level-1 meta-learner** $g$:

$$\hat{y} = g\!\left(\hat{f}_1(x), \hat{f}_2(x), \dots, \hat{f}_K(x)\right)$$

- **Leakage rule:** Level-1 must be trained strictly on **out-of-fold (OOF)** cross-validation predictions from Level-0, never on in-sample training predictions (otherwise $g$ overfits to whichever base model memorized the training set).
- Usually $g$ is a simple, regularized model (e.g. Ridge, Logistic Regression) to avoid overfitting on the meta-features.

---

### 4. Practical Deep Learning Ensembles & Production Trade-offs

Training $K$ independent large neural networks is expensive. Common practical alternatives:
- **Multi-seed / Multi-architecture averaging:** Average softmax probabilities (or logits) across 3–5 diverse models (e.g. CNN + ViT). Diversity across architectures beats averaging identical runs.
- **Weight Averaging (SWA / EMA):** Stochastic Weight Averaging or Exponential Moving Average of checkpoints along a single training trajectory gives ensemble-like smoothing at $1\times$ inference cost.
- **Production cost:** Ensembles typically add **+1–3% accuracy**, but multiply inference latency, memory, and maintenance by $K$. In latency-sensitive production systems, ensembles are often used offline as a **teacher** to distill knowledge into a single fast **student** model.
