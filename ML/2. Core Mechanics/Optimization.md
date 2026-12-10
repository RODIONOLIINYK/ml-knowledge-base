# Optimization
Part of [[Mindmap]]

Optimization adjusts model parameters $\theta$ to minimize an empirical loss function $\mathcal{L}(\theta)$ (see [[Loss Functions]]).

---

### 1. Gradient Descent

$$\theta_{t+1} = \theta_t - \eta g_t, \qquad g_t = \nabla_\theta \mathcal{L}(\theta_t)$$

- **Variants**: **Batch GD** (full dataset; exact, slow), **SGD** (1 sample; fast, high variance), **Mini-batch SGD** (subset; balances speed and stability—what DL libraries call "SGD").
- **Limitations of Vanilla SGD**: One global learning rate $\eta$ for all parameters (bad for sparse/mismatched scales), high sensitivity to $\eta$ (see [[Hyperparameter Tuning]]), oscillates in steep ravines while crawling across flat plateaus and saddle points.

---

### 2. Momentum Methods

- **Momentum (SGDM)**: Accumulates past updates as a directional low-pass filter ($\gamma \approx 0.9$):
  $$v_t = \gamma v_{t-1} + \eta g_t, \qquad \theta_{t+1} = \theta_t - v_t$$
  *(EMA variant: $v_t = \beta v_{t-1} + (1-\beta)g_t,\; \theta_{t+1} = \theta_t - \eta v_t$.)*
  Accelerates consistent directions and dampens ravine oscillations/noise, but can overshoot minima or lag when true gradient direction shifts rapidly.

- **Nesterov Accelerated Gradient (NAG)**: Evaluates a single gradient at the anticipated lookahead position $\theta_t - \gamma v_{t-1}$:
  $$v_t = \gamma v_{t-1} + \eta \nabla \mathcal{L}(\theta_t - \gamma v_{t-1}), \qquad \theta_{t+1} = \theta_t - v_t$$
  Anticipates overshooting and improves convex convergence from $\mathcal{O}(1/k)$ to $\mathcal{O}(1/k^2)$, though lookahead can occasionally damp a good step on non-convex surfaces.

---

### 3. Adaptive & Modern Optimizers

- **AdaGrad**: Scales $\eta$ per parameter using cumulative squared gradients (element-wise):
  $$G_t = G_{t-1} + g_t^2, \qquad \Delta\theta_t = -\frac{\eta}{\sqrt{G_t + \epsilon}} \odot g_t$$
  Strong for sparse features/embeddings, but $G_t$ grows monotonically and never forgets spikes $\implies \eta_{\text{eff}} \to 0$ and learning stalls.

- **RMSprop**: Replaces AdaGrad's sum with an exponential moving average (defaults $\beta = 0.9,\; \eta = 0.001$):
  $$v_t = \beta v_{t-1} + (1 - \beta) g_t^2, \qquad \Delta\theta_t = -\frac{\eta}{\sqrt{v_t + \epsilon}} \odot g_t$$
  Recovers from old spikes; memory timescale is $T \approx \frac{1}{1-\beta}$ (larger $\beta$ = smoother, slower adaptation). Lacks directional momentum.

- **AdaDelta**: Tracks EMAs of both squared gradients ($v_t$) and squared updates ($u_t$) to match update units to parameter units:
  $$v_t = \rho v_{t-1} + (1 - \rho) g_t^2, \quad \Delta\theta_t = -\frac{\sqrt{u_{t-1} + \epsilon}}{\sqrt{v_t + \epsilon}} g_t, \quad u_t = \rho u_{t-1} + (1 - \rho)(\Delta\theta_t)^2$$
  Eliminates manual $\eta$ (PyTorch adds multiplier `lr=1.0`), uses $u_{t-1}$ to avoid circularity, requires $\epsilon$ to bootstrap from $u_0 = 0$, and bounds per-step spike jumps. No directional momentum; small past updates can stall training.

- **Adam (Adaptive Moment Estimation)**: Combines momentum (1st moment) and RMSprop (uncentered 2nd raw moment) with zero-init bias correction (defaults $\eta = 0.001,\; \beta_1 = 0.9,\; \beta_2 = 0.999,\; \epsilon = 10^{-8}$):
  $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
  $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \Delta\theta_t = -\eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
  Scale-insensitive on consistent gradients ($\Delta\theta_t \approx -\eta \operatorname{sign}(g)$) and suppresses oscillations ($\hat{m}_t \to 0$ while $\hat{v}_t$ stays large). Setting $\beta_1 = 0$ yields bias-corrected RMSprop.

- **AdaMax**: Replaces Adam's $L_2$ denominator with a decaying $L_\infty$ max (default $\eta = 0.002$; retains momentum):
  $$u_t = \max(\beta_2 u_{t-1},\; |g_t|), \qquad \Delta\theta_t = -\eta \frac{\hat{m}_t}{u_t + \epsilon}$$
  No denominator bias correction and avoids squaring gradients; normalizes extreme spikes aggressively, though a huge spike can over-suppress later smaller gradients.

- **Nadam**: Replaces Adam's numerator with Nesterov-style lookahead (fixed-$\beta_1$ form; PyTorch uses scheduled `momentum_decay`):
  $$\tilde{m}_t = \beta_1 \hat{m}_t + \frac{(1 - \beta_1) g_t}{1 - \beta_1^t}, \qquad \Delta\theta_t = -\eta \frac{\tilde{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
  Reacts faster to genuine curvature changes (often fewer epochs on RNNs/LSTMs), but more sensitive to noisy mini-batches and prone to larger initial steps.

- **AdamW (Decoupled Weight Decay)**: Fixes standard Adam where coupled $L_2$ enters $m_t, v_t$ and under-regularizes parameters with large historical gradients. Shrinks weights directly outside adaptive scaling:
  $$\theta_{t+1} = (1 - \eta \lambda)\theta_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
  Default optimizer for modern deep learning.

- **Muon (MomentUm Orthogonalized by Newton-Schulz)**: Matrix-aware optimizer for 2D hidden weight matrices (Linear / [[Transformers]] layers) performing steepest descent under the spectral norm. Orthogonalizes Nesterov momentum $G = U \Sigma V^T$ toward its nearest semi-orthogonal polar factor $UV^T$ via ~5 quintic Newton-Schulz iterations ($X_0 = G / (\|G\|_F + \epsilon)$, transposing if tall so $X X^T \approx I$):
  $$X_{k+1} = a X_k + \left(b (X_k X_k^T) + c (X_k X_k^T)^2\right) X_k, \quad a \approx 3.4445,\; b \approx -4.7750,\; c \approx 2.0315$$
  - *Why it works (eliminates redundancy & captures diverse patterns)*: Raw momentum matrices have heavily skewed singular values, causing updates to repeatedly reinforce a few dominant directions. Snapping all non-zero singular values to $1$ ($U V^T$) makes update rows (or columns) **mutually orthogonal** ($X X^T = I$ / $X^T X = I$), wiping out directional redundancy and amplifying rare/underrepresented feature directions so layers learn distinct patterns simultaneously.
  - *Standard practice*: hybrid **Muon** (2D matrices, with decoupled weight decay and update-RMS scaling $0.2\sqrt{\max(A,B)}$) + **AdamW** (1D biases/norms, embeddings, LM head).

---

### 4. Practical Takeaways

- **Optimizer state** ($n$ params): SGD $\approx 0$; Momentum / NAG / AdaGrad / RMSprop / Muon $= n$; AdaDelta / Adam / AdaMax / Nadam / AdamW $= 2n$.
- **Selection**: Start with **AdamW** (plus **Muon** for 2D layers in large models); test **SGDM/NAG** for generalization studies, **AdaGrad/Adam/AdaMax** for sparse embeddings, and **AdaMax/RMSprop** under extreme gradient spikes.
- **Convergence $\neq$ Generalization**: Faster training convergence does not guarantee better validation performance (see [[Overfitting and Generalization]]); always tune $\eta$ independently per optimizer across multiple seeds.
- **Saddles & stability**: Deterministic first-order optimizers cannot escape exact zero-gradient/zero-state saddle points without perturbation. Warmup + LR schedules, data shuffling, normalization, and early stopping remain essential even for adaptive optimizers.

---

### 5. Gradient Pathologies in Deep Networks

As neural networks grow deeper, gradient descent faces three distinct failure modes:

#### Vanishing Gradients
- Gradients shrink exponentially toward $0$ through deep saturating activations (sigmoid, tanh; see [[Activation Functions]]).
- *Fix:* Non-saturating activations (ReLU/GELU), Batch/Layer Normalization, residual connections.

#### Exploding Gradients
- Gradients grow exponentially across layers, causing $\text{NaN}$ loss or wild parameter oscillation.
- *Fix:* **Gradient Clipping** and normalization.

#### The Shattered Gradient Problem
- Even when Batch Normalization prevents vanishing/exploding gradients, deep plain feedforward networks (without skip connections) still fail to train as depth increases.
- **What happens**: Gradients decorrelate exponentially fast across input space, resembling **white noise**—stacking piecewise-linear activations (ReLU) partitions input space into exponentially many tiny sub-regions so nearby inputs $x$ and $x + \epsilon$ have unrelated gradients.
- **How it is Solved**: **Residual Connections (Skip Connections)** ($x_{l+1} = x_l + F(x_l)$) in ResNets and [[Transformers]] provide a linear identity highway ($\nabla x_l = \nabla x_{l+1} + \dots$), keeping gradients correlated and smooth so first-order optimizers can descend.

---

### 6. Gradient Stabilization Mechanisms

- **Gradient Clipping**: Rescales the gradient vector whenever its norm exceeds a threshold (e.g., $1.0$ or $5.0$), preventing exploding updates (crucial in [[RNNs]] and [[Transformers]]):
  $$\mathbf{g} \leftarrow \mathbf{g} \cdot \frac{\text{threshold}}{\max(\|\mathbf{g}\|, \text{threshold})}$$
- **Batch Normalization (BatchNorm)**: Normalizes activations across the mini-batch so each layer sees stable mean/variance; enables higher learning rates and adds mild regularization (see [[Overfitting and Generalization]]).
- **Layer Normalization (LayerNorm)**: Normalizes across features of each sample independently of batch size; standard in NLP and [[Transformers]].
- **Skip / Residual Connections**: Preserves correlated gradient flow across deep stacks (resolving shattered and vanishing gradients).
