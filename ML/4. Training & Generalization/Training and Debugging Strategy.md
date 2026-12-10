# Training and Debugging Strategy
Part of [[Mindmap]]

When building any machine learning or deep learning model, a core principle is: **20% of the time is spent choosing the algorithm, and 80% is spent constructing a good dataset, tuning, and debugging**.

The most common trap is starting with a huge, complex model right away. Instead, define the goal clearly first ([[Problem Formulation and Goal Discovery]]), simplify everything, verify that the training loop works, and add complexity one change at a time.

---

### 1. Sanity Check: Overfit a Single Small Batch First

Before training on the entire dataset (and after setting targets and baselines in [[Problem Formulation and Goal Discovery#2. Irreducible Error & Baselines|Irreducible Error & Baselines]]):
- Take a **single small batch** (e.g., 4 to 8 samples).
- Train the model on this tiny batch for many epochs until the error drops to **0** and loss reaches minimum.
- If the model **cannot** drive loss to zero on 4 samples, **there is a bug in the code**:
  - Labels are scrambled, wrong, or misaligned with inputs.
  - Learning rate is too high (exploding loss) or far too small.
  - The loss function does not match the output activation (e.g., applying Softmax twice or passing logits to a loss expecting probabilities).
  - Backpropagation bug (forgot optimizer step, forgot to zero gradients, or tensors are detached).
- Only when the model easily overfits a single batch do we know the training loop functions properly.

---

### 2. The Strict Order: Tackle Underfitting FIRST, then Overfitting SECOND

Never try to fix everything at the same time. Address errors in a strict two-step sequence:

#### Step 1: Tackle Underfitting (High Bias) FIRST
- **Symptom**: Model has high training error (cannot fit the training set compared to baseline/irreducible error).
- **How to fix**:
  1. Audit the architecture for bottlenecks ([[Architectures#Architecture Bottlenecks Audit|Architecture Bottlenecks]]) or increase capacity (more layers/units).
  2. Switch to a better-matched model family (e.g., MLP $\to$ [[CNNs]] or [[Transformers]]).
  3. Engineer more informative features ([[Data Preparation and Feature Engineering#Feature Extraction vs. Feature Engineering|Feature Engineering]]).
  4. Remove or decrease regularization (reduce $L_1/L_2$ penalty or Dropout).
  5. Train for more epochs / tune learning rate ([[Hyperparameter Tuning]]).

#### Step 2: Tackle Overfitting (High Variance) SECOND
- **Symptom**: Model has very low training error, but high validation/test error (large generalization gap).
- **How to fix**: See [[Overfitting and Generalization]] and [[Data Augmentation]] (more data, augmentation, Batch/Layer Norm, Dropout, $L_1/L_2$, early stopping, reduce model size).

---

### 3. What if We Have BOTH Underfitting and Overfitting at the Same Time?

This happens when:
- Training error is high compared to human baseline (e.g., 15% error vs. 1% human error) $\to$ **Underfitting**.
- AND test error is even higher (e.g., 30% error vs. 15% train error) $\to$ **Overfitting**.

**The trap:** Reducing model size or adding heavy $L_2$ regularization makes training error even worse (25% train error). Only making the model bigger leaves test error bad.

**The Solution:**
1. **First, solve underfitting**: Increase capacity or remove architectural bottlenecks until training error is low (~1–2%).
2. **Second, solve overfitting without reducing capacity**:
   - Collect more data or apply [[Data Augmentation]].
   - Use **BatchNorm / LayerNorm**, **Dropout**, or **early stopping**.
   - This closes the generalization gap while keeping the model expressive enough to learn the task.

---

### 4. Incremental Complexity Rule & Iterative Loop

1. Confirm goal alignment, [[Loss Functions#4. Loss Design Principles & Multi-Term Agreement|loss agreement]], and a simple baseline ([[Problem Formulation and Goal Discovery]]).
2. Verify the pipeline by overfitting a single small batch.
3. **Change only ONE thing at a time**: add one feature, architectural tweak, or tuning change; keep it only if validation improves, otherwise revert.
4. Stabilize deep training via gradient clipping, normalization, and residual connections (see [[Optimization#6. Gradient Stabilization Mechanisms|Gradient Stabilization]]).
5. Tune hyperparameters methodically ([[Hyperparameter Tuning]]).
6. When performance plateaus:
   - Inspect failures via [[Error Analysis and Distribution Shift]].
   - Audit for architectural limits via [[Architectures#Architecture Bottlenecks Audit|Architecture Bottlenecks]].
   - Verify on OOD slices that the model isn't exploiting shortcuts ([[Shortcut Learning]]).

---

### Related Notes
- [[Problem Formulation and Goal Discovery]]
- [[Overfitting and Generalization]]
- [[Shortcut Learning]]
- [[Optimization]]
- [[Architectures]]
- [[Error Analysis and Distribution Shift]]
