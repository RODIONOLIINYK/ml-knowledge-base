# Loss Functions
Part of [[Mindmap]]

A **loss function** (or cost function / error function) measures how wrong a model's predictions are compared to the ground truth targets. The optimization algorithm uses the gradient of this loss function to update the model's weights via backpropagation.

Choosing the correct loss function depends on the task (regression, classification, or metric embedding) and the data distribution (such as presence of outliers or class imbalance).

---

### 1. Regression Loss Functions

#### Mean Squared Error (MSE / L2 Loss)
- Calculates the average of the squared differences between predicted values $\hat{y}$ and actual targets $y$:
  $$\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$
- **Gradient**: $\frac{\partial L}{\partial \hat{y}} = -2(y - \hat{y})$. As predictions get closer to the target, the gradient smoothly shrinks to 0.
- **Sensitivity to Outliers**: Because errors are **squared**, MSE punishes large errors very harshly. If a dataset has extreme outliers, MSE forces the model to tilt its parameters heavily to accommodate them, which can ruin predictions for normal samples.

#### Mean Absolute Error (MAE / L1 Loss)
- Calculates the average of the absolute differences between predictions and targets:
  $$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|$$
- **Gradient**: Constant magnitude ($\pm 1$), regardless of how large or small the error is.
- **Robust to Outliers**: Because errors are treated linearly, outliers do not dominate the training process.
- **Drawback**: Not differentiable at zero (requires subgradient), and because the gradient does not shrink near the minimum, the optimizer can oscillate around the optimum without fine learning rate decay.

#### Huber Loss (Smooth L1 Loss)
- Combines the best properties of MSE and MAE by switching between them using a threshold parameter $\delta$:
  $$\mathcal{L}_{\delta}(y, \hat{y}) = \begin{cases} \frac{1}{2}(y - \hat{y})^2 & \text{for } |y - \hat{y}| \le \delta \quad \text{(acts like MSE)} \\ \delta \cdot \left(|y - \hat{y}| - \frac{1}{2}\delta\right) & \text{for } |y - \hat{y}| > \delta \quad \text{(acts like MAE)} \end{cases}$$
- For small errors ($|y - \hat{y}| \le \delta$), it is quadratic and smooth like MSE, making convergence stable near zero.
- For large outlier errors ($|y - \hat{y}| > \delta$), it becomes linear like MAE, protecting the model from outlier distortion.

#### Ordinary Least Squares (OLS)
- The classical **analytical (closed-form)** solution to linear regression that finds weights minimizing the sum of squared residuals:
  $$\mathbf{w} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$
- Unlike gradient descent, OLS computes optimal weights directly in one mathematical step without epochs or learning rates.
- *Limitations:* Requires constructing and inverting the $(D \times D)$ Gram matrix $\mathbf{X}^T \mathbf{X}$, which is computationally expensive ($\mathcal{O}(N D^2 + D^3)$) for large feature dimensions $D$, and fails if features are collinear (singular matrix).

---

### 2. Classification Loss Functions

#### Binary Cross-Entropy (BCE / Log Loss)
- Used for binary classification (predicting probability $\hat{p} \in [0, 1]$ via Sigmoid):
  $$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \ln(\hat{p}_i) + (1 - y_i) \ln(1 - \hat{p}_i) \right]$$
- If true label $y = 1$, loss is $-\ln(\hat{p})$. If true label $y = 0$, loss is $-\ln(1 - \hat{p})$.
- Heavily penalizes **confident wrong predictions**: if true label is 1 and the model predicts $\hat{p} = 0.01$, loss approaches $\infty$.

#### Categorical Cross-Entropy (CCE)
- Used for multi-class classification across $C$ mutually exclusive classes (with Softmax output):
  $$\mathcal{L}_{\text{CCE}} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{c=1}^{C} y_{i,c} \ln(\hat{p}_{i,c})$$
- Only the predicted probability for the actual true class contributes to the loss (since $y_{i,c} = 0$ for all other classes).

#### Focal Loss
- An extension of cross-entropy specifically designed for heavily imbalanced datasets (see [[Imbalanced Datasets]]):
  $$\mathcal{L}_{\text{Focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
- The modulating factor $(1 - p_t)^\gamma$ automatically down-weights the loss assigned to easy, well-classified examples (where $p_t \approx 0.9$), focusing the gradient updates on rare, hard negative samples.

#### Hinge Loss (SVM Margin Loss)
- Used in Support Vector Machines (SVMs) with target labels $y \in \{-1, +1\}$:
  $$\mathcal{L}_{\text{Hinge}} = \max(0,\; 1 - y \cdot \hat{y})$$
- If the prediction is correct and beyond the margin boundary ($y \cdot \hat{y} \ge 1$), loss is exactly **0**.
- If the sample violates the margin boundary ($y \cdot \hat{y} < 1$), it incurs a linear penalty proportional to the violation distance.

---

### 3. Metric & Representation Loss Functions

Used when training models to generate vector embeddings where semantic similarity maps to geometric distance:

- **Contrastive Loss (Pairwise)**: Minimizes distance for similar pairs ($y = 1$) and enforces a minimum margin threshold $m$ for dissimilar pairs ($y = 0$).
- **Triplet Loss**: Compares an Anchor ($A$), a Positive ($P$), and a Negative ($N$), requiring $d(A, P) + \alpha \le d(A, N)$.
- **InfoNCE / Batch Contrastive**: Softmax cross-entropy over an $N \times N$ similarity matrix across a whole mini-batch (powers CLIP and modern sentence embeddings).

*(See complete details and mathematical formulas in [[Embeddings and Metric Learning]]).*

---

### 4. Loss Design Principles & Multi-Term Agreement

#### Why the Loss Function Matters Most After Goal Definition
The loss function operationally encodes the model's goal into gradients—it dictates:
- **What to predict**: MSE drives predictions toward the conditional mean $\mathbb{E}[Y \mid X]$; MAE targets the conditional median; Cross-Entropy (a strictly proper scoring rule) targets calibrated class probabilities $P(Y \mid X)$; ranking/metric losses target relative ordering.
- **How to penalize errors**: Symmetric vs. asymmetric costs, outlier sensitivity (MSE vs. Huber/MAE), or margin enforcement (Hinge/Triplet).
- **What samples to focus on**: Uniform sample weighting vs. focusing gradient updates on hard or minority examples (e.g. [[Loss Functions#Focal Loss|Focal Loss]], class weighting, hard-negative mining).

#### Multi-Term / Composite Loss Agreement (Zero-Loss Consistency)
When combining multiple non-negative loss terms into a composite objective:
$$\mathcal{L}_{\text{total}}(\theta) = \sum_{k=1}^{K} \lambda_k \mathcal{L}_k(\theta), \quad \mathcal{L}_k \ge 0$$
the component losses must **agree on the optimal solution** (**consistent global minimum / zero-loss agreement**):
$$\arg\min \mathcal{L}_{\text{total}}(\theta) = \bigcap_{k=1}^{K} \arg\min \mathcal{L}_k(\theta)$$

- **Sample-Level Rule**: If a perfect prediction $\hat{y}^*$ achieves $\mathcal{L}_i(y, \hat{y}^*) = 0$ on a sample under one loss term, **every other loss term $\mathcal{L}_j$ must also attain its minimum (ideally $0$) on that same prediction**.
- **Why Disagreement Breaks Training**: If terms have disjoint optima ($\bigcap_k \arg\min \mathcal{L}_k = \emptyset$), they pull shared parameters in opposing directions (**conflicting gradients**, $\langle \nabla_\theta \mathcal{L}_i, \nabla_\theta \mathcal{L}_j \rangle < 0$). Even near the true answer, the non-zero term keeps pushing predictions away from the optimum, producing a frustrated compromise where *none* of the objectives is properly satisfied.
- **Design Check**: Verify on ground-truth inputs ($\hat{y} = y$) that all data-fidelity, auxiliary, and structural constraint losses evaluate to $0$ (exact null-space matching) and operate on consistent target parameterizations/scales.
- **Caveat (Intentional Trade-Offs)**: Some terms intentionally compete with exact data fit (e.g. $L_2$ weight decay, KL compression penalties, or genuinely conflicting multi-task goals). There, strict zero-loss agreement cannot hold—treat optimization explicitly as a **Pareto trade-off** and manage scale/conflict via loss scaling, dynamic weighting (uncertainty weighting, **GradNorm**), or gradient surgery (**PCGrad**).
