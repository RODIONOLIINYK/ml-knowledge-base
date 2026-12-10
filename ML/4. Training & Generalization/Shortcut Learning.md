# Shortcut Learning
Part of [[Mindmap]]

Neural networks follow the **law of least effort** (Geirhos et al., 2020): under standard empirical risk minimization (ERM), they latch onto the simplest statistical regularities that minimize training loss—such as spurious backgrounds, high-frequency textures, metadata artifacts, or dominant historical features—instead of learning complex, causal patterns.

Standard i.i.d. validation sets **hide** shortcuts because the same spurious correlations appear in both training and validation splits.

---

### How to Force Complex, Causal Pattern Learning

1. **Break Spurious Correlations in Data (Counterfactual & Targeted Augmentation)**:
   - Randomize, mask, or swap shortcut-prone attributes while preserving the true label—e.g., background masking/cropping, style transfer, paired contrasting views ([[CNN Models Evaluation]]), or randomly dropping dominant history features ([[Data Augmentation#3. Counterfactual Augmentation (Feature / History Masking)|Feature/History Masking]]).
   - Balance training groups so spurious attributes become statistically independent of $y$.

2. **Hard Negative Mining & Worst-Group Optimization**:
   - Actively mine and feed **hard negatives** / counter-examples where the shortcut predicts the wrong label, forcing the model to use genuine discriminative features.
   - When shortcut groups are known, minimize worst-case group risk (**Group DRO**) instead of average ERM loss so easy majority shortcuts stop dominating updates.

3. **Hard-Example Losses, Auxiliary Objectives & Inductive Bias**:
   - Use losses that down-weight easy shortcut-solved samples and focus gradients on hard cases (e.g., [[Loss Functions#Focal Loss|Focal Loss]], hard-negative contrastive/triplet losses in [[Embeddings and Metric Learning]]).
   - Add **multi-task / auxiliary heads** or domain-adversarial objectives ([[Error Analysis and Distribution Shift#3. Domain Adaptation|DANN]]) to separate spurious factors from the core representation, and choose [[Architectures]] whose inductive bias matches the causal task structure.
   - *RecSys example*: Decoupling a dedicated unseen discovery head with feature-group dropout to prevent tabular repeat features from starving sequence attention (see [[Recommendation Systems#Repeat-vs-Unseen Imbalance & Shortcut Collapse]]).

4. **OOD Challenge Evaluation & Representation Audits**:
   - Build **out-of-distribution (OOD)** validation slices where spurious correlations are removed or inverted.
   - Audit learned mechanisms via feature ablation, visual saliency ([[CNN Models Evaluation|Grad-CAM]]), embedding clustering, and manual [[Error Analysis and Distribution Shift]].

> **Caveat ("Whac-A-Mole" Effect):** Shortcuts come in multiples—removing one spurious cue often causes the model to pivot to the next easiest artifact. Preventing shortcut learning requires continuous OOD error analysis rather than a one-time fix.

---

### Related Notes
- [[Data Augmentation]]
- [[Overfitting and Generalization]]
- [[Training and Debugging Strategy]]
- [[Error Analysis and Distribution Shift]]
- [[CNN Models Evaluation]]
- [[Recommendation Systems]]
