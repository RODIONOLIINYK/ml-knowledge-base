# Hyperparameter Tuning
Part of [[Mindmap]]

Hyperparameter tuning is finding the external settings of a model (such as learning rate, batch size, number of layers, or regularization weights) that lead to the best validation performance.

---

### 1. Which Hyperparameters to Tune? (Sensitivity Analysis)

Not all hyperparameters have an equal impact on model performance:
- We are **more sensitive to some hyperparameters than others**.
- The sensitivity **depends on the choice of model**.
- **Sensitivity is always relative to default values!** (For example, if using bad settings like all-zeros weight initialization or vanilla SGD with no momentum, switching to good defaults will make a massive difference).

#### Approximate Sensitivity Table:

| Hyperparameter | Approximate Sensitivity | Details & Rule of Thumb |
| :--- | :--- | :--- |
| **Learning rate ($\alpha$)** | **High** | The single most critical hyperparameter. Make sure it is in the correct order of magnitude. |
| **Learning rate schedule** | **High** | How learning rate decays over epochs (e.g. step decay, cosine annealing) heavily impacts convergence. |
| **Layer size** | **High** | Number of hidden units or feature channels in each layer. |
| **Loss function** | **High** | Selecting the correct objective function (e.g. cross-entropy vs MSE vs focal loss) directly steers optimization. |
| **Weight initialization** | **Medium** | Using He/Xavier initialization vs random uniform. Usually well-handled by framework defaults. |
| **Model depth** | **Medium** | Total number of layers in the network. |
| **Layer params (e.g. kernel size)** | **Medium** | Receptive field parameters like kernel size, stride, and padding in [[CNNs]]. |
| **Weight of regularization** | **Medium** | L2 weight decay factor ($\lambda$) or Dropout rate ($p$). |
| **Optimizer choice** | **Low** | Adam, AdamW, or RMSProp with default settings usually perform reliably across tasks. |
| **Other optimizer params (e.g. Adam $\beta_1, \beta_2$)** | **Low** | Rarely need to deviate from standard defaults ($\beta_1 = 0.9, \beta_2 = 0.999$). |
| **Batch size** | **Low** | Powers of two (32, 64, 128). If you adjust the learning rate alongside batch size, differences are small. |
| **Nonlinearity** | **Low** | ReLU, LeakyReLU, GELU, or ELU generally give comparable results, with ReLU being standard. |

---

### 2. Methods to Choose & Search Hyperparameters

#### Method 1: Intuition & Domain Understanding
- Choose values based on understanding of the algorithm and task.
- For example, if training with Adam optimizer, we know a learning rate around $10^{-3}$ or $3 \cdot 10^{-4}$ is usually a safe starting point. If using deep transformers, we know warmup schedules are necessary.

#### Method 2: Grid Search
- We define a table with min and max bounds and discrete step values for each hyperparameter, and test **every possible combination**.
- **How it works:** If we select 4 values for learning rate and 3 values for batch size, we train $4 \times 3 = 12$ models.
- **Problem with Grid Search:** It is very slow and computationally expensive. If some parameters have low sensitivity (like batch size), grid search wastes GPU hours testing combinations that barely change the result.

#### Method 3: Random Search
- Instead of testing a rigid grid, we sample random values uniformly or logarithmically across the parameter ranges.
- **Why Random Search beats Grid Search:** High-sensitivity parameters (like learning rate) get evaluated at many distinct values, rather than repeatedly testing the same few values across redundant grid rows.

#### Method 4: Coarse to Fine (The Most Practical & Used Method)
1. **Coarse search:** First, run a wide Random Search over broad orders of magnitude (for example, testing learning rates from $10^{-5}$ up to $10^{-1}$).
2. **Find the best domain:** Inspect results to see which range yields the lowest validation error (e.g. between $10^{-3}$ and $5 \cdot 10^{-3}$).
3. **Fine search:** Zoom in on that best-performing domain and build a tighter grid or run another denser random search in that narrow window to find the optimal point.

#### Method 5: Bayesian Hyperparameter Optimization
- A smart automated optimization technique that learns from past trials instead of sampling randomly.
- **How it works:**
  - It maintains a probabilistic model (surrogate model) of the relationship between hyperparameters and model error.
  - For each new trial, it intelligently selects the next set of hyperparameters by balancing:
    1. **Exploitation:** Testing values close to where past trials got the best score.
    2. **Exploration:** Testing values in unexplored regions where uncertainty is high, to ensure no global minimum is missed.
