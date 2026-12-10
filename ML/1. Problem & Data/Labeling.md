# Labeling & Ground Truth
Part of [[Mindmap]]

In supervised learning, **labels** (targets, $y$) define the ground-truth values a model is trained to predict from input features $\mathbf{x}$.

---

### 1. Labeling Paradigms

- **Classification Labels**: Discrete categorical classes ($y \in \{0, 1\}$ or $y \in \{1, \dots, C\}$).
  - *Preference / Pairwise Ranking Labels*: Instead of absolute scoring, items are compared pairwise. For linear scores $s = \mathbf{w}^T \mathbf{x}$, the preference probability for item $A$ over item $B$ is modeled via sigmoid:
    $$\hat{p} = \sigma(s_A - s_B) = \sigma\big(\mathbf{w}^T (\mathbf{x}_A - \mathbf{x}_B)\big)$$
    Setting target $y = 1$ when $A \succ B$ trains the model via Binary Cross-Entropy without requiring explicit numeric ratings.

- **Regression Labels**: Continuous numerical targets ($y \in \mathbb{R}$), such as prices, durations, or physical measurements.

- **Spatial & Detection Labels (Bounding Boxes)**:
  - Bounding boxes must enclose **only the visible pixels** of the target object as tightly as possible.
  - Never label occluded or hidden regions; doing so trains the model to associate background features (e.g. tree branches) with the target class.

---

### 2. Label Quality & Dataset Hygiene

#### Finding Mislabeling in Datasets & High-Loss Inspection
- Noisy or incorrect ground-truth labels corrupt gradient updates and cap model performance.
- *Detection*: Rank validation samples by their loss $\mathcal{L}(\hat{y}, y)$ in descending order. Outliers with extremely high loss—where the model is confident but marked incorrect—are frequently mislabeled in the ground truth.
- Review and correct these high-loss samples before modifying model architectures.

#### Target Leakage
- Occurs when an input feature inadvertently contains proxy information about the label that will not be available during production inference (e.g. including `refund_timestamp` when predicting product return probability).
- *Prevention*: Ensure strict temporal splitting and verify feature availability at the point of inference.

#### Manual vs. Automated Labeling
- *Manual*: Human annotators label samples following strict annotation guidelines.
- *Programmatic / Weak Supervision*: Rule-based heuristics or foundational models generate noisy candidate labels (e.g., Snorkel), refined through agreement modeling.
- *Active Learning*: Iteratively query human annotators only for samples where the model has the highest predictive entropy/uncertainty.

---

### 3. Target Granularity & Hierarchical Decomposition

**Target granularity** is the level of specificity in the label space $y$. A core design principle is to **make the target only as specific as the downstream task requires**:
- **Why Coarser Targets Generalize Better**: Reducing output cardinality $C$ increases samples per class ($N/C$), reduces label ambiguity/noise, and lowers sample complexity and variance. Predicting fine-grained classes when only a coarse decision is needed wastes model capacity on irrelevant distinctions.
- **Caveat (Task Sufficiency)**: Do not over-coarsen past what the task requires; collapsing distinctions that matter downstream (e.g., margin or pack-size differences) causes irreversible information loss.

When a **fine-grained prediction is required** (e.g., predicting exact SKUs like `Coca-Cola 2L` vs. `Coca-Cola 5L` in next-basket recommendation), avoid treating variants as isolated, atomic classes. Two main strategies preserve generalization:

1. **Coarse-to-Fine / Hierarchical Decomposition (Multi-Stage or Multi-Head)**:
   - Factorize the target into a coarse prediction followed by a fine attribute prediction:
     $$P(\text{Brand}, \text{Size} \mid \mathbf{x}) = P(\text{Brand} \mid \mathbf{x}) \cdot P(\text{Size} \mid \text{Brand}, \mathbf{x})$$
   - *Advantage*: The coarse model pools data across all variants (`2L`, `5L`, `330ml`), while the fine model can learn cross-brand attribute patterns (e.g., household preference for bulk `5L` bottles).
   - *Trade-off — Error Propagation*: In a hard cascade, an early coarse mistake cannot be recovered downstream. Mitigate by multiplying **soft probabilities** rather than passing hard `argmax` decisions, or by using **Hierarchical Multi-Task Learning (HMTL)** (a shared backbone with both coarse and fine heads).

2. **Single-Model Feature & Representation Sharing (Combating Sparsity)**:
   - If predicting at the fine SKU level in one model, never represent items purely as orthogonal one-hot IDs. Link similar items (`Coca-Cola 2L` and `Coca-Cola 5L`) via:
     - **Shared Taxonomy & Attribute Features**: Include `brand`, `category`, `package_size`, and **aggregated historical statistics** (e.g., user affinity/recency at the brand and category levels) so statistical strength transfers across variants.
     - **Compositional Embeddings**: Build item representations by combining shared attribute embeddings with the SKU embedding:
       $$\mathbf{v}_{\text{item}} = \mathbf{e}_{\text{sku}} + \mathbf{e}_{\text{brand}} + \mathbf{e}_{\text{category}} + \mathbf{e}_{\text{size}}$$
     - **Hierarchical / Auxiliary Losses**: Add a coarse-level auxiliary loss or tree-distance penalty so errors between siblings (`Coca-Cola 2L` vs. `5L`) are penalized less than cross-category errors (`Coca-Cola` vs. `Detergent`).

---

### Related Notes
- [[Data Preparation and Feature Engineering]]
- [[Imbalanced Datasets]]
- [[Loss Functions]]
- [[Evaluation]]
- [[Recommendation Systems]]
