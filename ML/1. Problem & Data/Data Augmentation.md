# Data Augmentation
Part of [[Mindmap]]

**Data augmentation** expands effective dataset diversity and training signal by creating label-preserving transformations, auxiliary supervision views, counterfactual feature interventions, or synthetic samples. It improves generalization ([[Overfitting and Generalization]]), addresses scarcity ([[Imbalanced Datasets]]), and breaks spurious correlations ([[Shortcut Learning]]).

---

### 1. Input-Space Transformations
- Applies realistic perturbations to existing inputs while keeping the label $y$ invariant: rotating, horizontal flipping, cropping, shifting, or synthetically darkening an image.
- **Color & Lighting Distortions**: Adjusting brightness, contrast, hue, and saturation (color jitter) so predictions hold across lighting conditions.
- **Rule**: Only apply transformations that preserve valid ground truth (e.g., never vertically/horizontally flip digits like `6` and `9`).
- *Targeted CV interventions*: Cropping, background masking, and paired same-angle views to break background shortcuts (see [[CNN Models Evaluation]]).
- *Data-level domain adaptation*: Synthetically darkening photos, adding motion blur, lens glare, or background audio noise to match target deployment conditions (see [[Error Analysis and Distribution Shift#3. Domain Adaptation|Domain Adaptation]]).

---

### 2. Task-Level Supervision (Multi-Horizon & Auxiliary Targets)
- When positive labels are sparse under a strict target (e.g., immediate purchase in 1 day), define multiple related targets on the same input $\mathbf{x}_t$—such as longer horizons ($y^{(1\text{d})}, y^{(30\text{d})}, y^{(60\text{d})}$) or denser proxy actions.
- Longer horizons provide denser positive gradients for shared representations without duplicating or interpolating inputs.
- *Caveats*: Targets from the same $\mathbf{x}_t$ are nested ($y^{(1\text{d})}=1 \implies y^{(30\text{d})}=1$), not i.i.d. samples—use **Multi-Task Learning** (separate heads, e.g., MMoE/PLE) or **horizon-conditioned prediction** $f(\mathbf{x}_t, h) \to y^{(h)}$ rather than mixing horizons in one unconditioned head; guard against negative transfer and right-censoring bias.

---

### 3. Counterfactual Augmentation (Feature / History Masking)
- **Idea**: When one regime is abundant (e.g., warm-start / repeat interactions) and another is scarce (e.g., cold-start / novel discovery), randomly mask or drop dominant historical or shortcut features in $\mathbf{x}$ while keeping the label $y$ (e.g., *DropoutNet*, sequence history masking, or structured feature-group dropout).
- **Why It Works**: Prevents the model from over-relying on a single shortcut feature (e.g., `previously_interacted == True`) and forces shared representations to learn from transferable attributes and context (see [[Shortcut Learning]] and [[Recommendation Systems#Repeat-vs-Unseen Imbalance & Shortcut Collapse]]).
- **Caveat (Distribution Shift & Calibration Bias)**: A warm sample with masked history is **not** drawn from the same distribution as a genuine cold-start event. Use masking as train-time regularization/auxiliary supervision, and always evaluate and calibrate probabilities on unmasked, true-distribution validation splits.

---

### 4. Synthetic Data & Feature-Space Resampling
- **Synthetic Data Generation**: When real data is scarce, expensive, or privacy-restricted, generate synthetic samples—e.g., 3D rendering of vehicles in varied weather, synthetic text edge cases, or simulated reflections/darkness targeting gaps found via [[Error Analysis and Distribution Shift]].
- **Minority Resampling (SMOTE)**: Interpolates between neighboring minority-class vectors in feature space (see [[Imbalanced Datasets#2. Resampling Techniques (Data-Level)|Imbalanced Datasets]]).
- **Multi-View Self-Supervised Augmentations**: Random crops/jitter/masking to form positive pairs in contrastive and self-distillation training (see [[Embeddings and Metric Learning]] and [[Unsupervised Learning]]).

---

### Related Notes
- [[Overfitting and Generalization]]
- [[Shortcut Learning]]
- [[Imbalanced Datasets]]
- [[Error Analysis and Distribution Shift]]
- [[CNN Models Evaluation]]
- [[Recommendation Systems]]
