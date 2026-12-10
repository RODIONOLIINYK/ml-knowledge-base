# Embeddings and Metric Learning
Part of [[Mindmap]]

In machine learning, **embeddings** are dense numerical vectors in a continuous vector space ($\mathbb{R}^D$) that represent complex real-world entities (words, sentences, images, audio clips, or products). 

The goal of **metric learning** is to train an encoder (such as a CNN, Transformer, or RNN) such that **semantic similarity corresponds directly to geometric proximity**:
- Similar items (e.g. two photos of the same dog, or two sentences with identical meaning) should be close together (high cosine similarity / low Euclidean distance).
- Dissimilar items should be pushed far apart.

---

### 1. Pairwise Contrastive Loss (Siamese Networks)

Introduced for Siamese Networks, this approach trains on pairs of examples $(x_1, x_2)$ with a binary similarity label $y \in \{0, 1\}$:

- **Similar pair ($y = 1$)**: We want the distance $d(x_1, x_2)$ to be as close to **zero** as possible. Loss is simply the squared distance:
  $$\mathcal{L}_{\text{similar}} = \frac{1}{2} \|f(x_1) - f(x_2)\|^2$$
- **Dissimilar pair ($y = 0$)**: We set a **margin threshold ($m$)**. If the dissimilar pair is already further apart than $m$, loss is zero. If they are closer than $m$, we penalize the model to push them away:
  $$\mathcal{L}_{\text{dissimilar}} = \frac{1}{2} \max\Big(0,\; m - \|f(x_1) - f(x_2)\|\Big)^2$$

Combined loss:
$$\mathcal{L}_{\text{contrastive}} = \frac{1}{2} y \cdot \|f(x_1) - f(x_2)\|^2 + \frac{1}{2} (1 - y) \cdot \max\Big(0,\; m - \|f(x_1) - f(x_2)\|\Big)^2$$

---

### 2. Triplet Loss (Anchor, Positive, Negative)

Popularized by **FaceNet** for facial verification, Triplet Loss trains with three samples at the same time:
- **Anchor ($A$)**: The reference sample.
- **Positive ($P$)**: Another sample belonging to the same class or with the same meaning as $A$.
- **Negative ($N$)**: A sample belonging to a different class or with a different meaning.

We want the anchor to be closer to the positive than to the negative by at least a safety margin $\alpha$:
$$d(A, P) + \alpha \le d(A, N)$$

The loss function is:
$$\mathcal{L}_{\text{triplet}} = \max\Big(0,\; \|f(A) - f(P)\|^2 - \|f(A) - f(N)\|^2 + \alpha\Big)$$

- If the negative is already further away than the positive plus margin $\alpha$, loss is **0**.
- Otherwise, the optimizer pushes $N$ further away from $A$ and pulls $P$ closer to $A$.
- **Hard Negative Mining**: Triplet loss trains much faster and better if you don't pick random negatives, but pick "hard negatives" (negative samples that the model currently mistakenly places very close to the anchor).

---

### 3. Batch Contrastive Learning & InfoNCE (Modern Standard: CLIP, SimCLR, BGE)

Instead of sampling individual pairs or triplets (which is slow and requires tricky negative mining), modern foundation models compare **every sample in a mini-batch against all other samples simultaneously**:

- In a batch of $N$ pairs (e.g. 1,024 image-text pairs): $[(I_1, T_1), (I_2, T_2), \dots, (I_N, T_N)]$.
- For image $I_i$, the matching text $T_i$ is the **single positive**.
- All the other $N - 1$ texts ($T_j, j \neq i$) in that batch automatically serve as **$N - 1$ negative examples**!
- The model computes an $N \times N$ similarity matrix using cosine similarity and applies a Softmax with cross-entropy:
  $$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp\big(\text{sim}(I_i, T_i) / \tau\big)}{\sum_{j=1}^{N} \exp\big(\text{sim}(I_i, T_j) / \tau\big)}$$
  *(where $\tau$ is a temperature hyperparameter that controls how sharp the probability distribution is).*

This is how **CLIP** (image-to-vector & text-to-vector), **Sentence-BERT / BGE** (text embeddings), and **CLAP** (audio-to-vector) are trained.

---

### 4. Classification with Angular Margin (ArcFace / CosFace)

Instead of comparing pairs or batches, this method trains the model as a standard **classification model** (e.g. classifying which of 100,000 human identities or audio speakers an example belongs to), but changes how the final layer computes logits:
- Embeddings and weight vectors are normalized to live on a unit hypersphere ($\|x\| = 1$).
- In **ArcFace**, an angular margin $m$ is added directly inside the angle with the true class: $\cos(\theta + m)$.
- This forces all embeddings belonging to the same person/class to compress into an extremely tight cone on the hypersphere, while keeping different classes far apart.
- **After training:** We discard the classification layer entirely! The output vector of the penultimate layer is our high-performance vector embedding.

---

### 5. Self-Distillation Without Negatives (BYOL, DINO)

Standard contrastive learning requires negative samples so the model doesn't suffer from **representation collapse** (where the network cheats by mapping every single input to the exact same constant zero vector).

Models like **BYOL** and **DINO** train **without any negative examples at all**:
- Two different augmented views of the same image are passed into a **Student** network and a **Teacher** network.
- The Student is trained to predict the Teacher's representation.
- The Teacher's weights are not updated by gradient descent; instead, they are an Exponential Moving Average (EMA) of the Student's weights.
- Mathematical tricks (centering and sharpening) prevent representation collapse without needing negative pairs.

---

### 6. Bi-Encoder (Siamese) vs. Cross-Encoder (Joint Encoding)

When selecting or fine-tuning a pretrained similarity model, **training objective and architecture dictate the inference algorithm**:

| Dimension | Bi-Encoder (Siamese / Two-Tower) | Cross-Encoder (Joint Pair Encoding) |
| :--- | :--- | :--- |
| **Input & Attention** | Encodes $A$ and $B$ **independently** into vectors $\mathbf{u}, \mathbf{v}$ (no cross-attention between $A$ and $B$). | Concatenates `[CLS] A [SEP] B [SEP]` and runs **full cross-attention** between all tokens of $A$ and $B$. |
| **Training Objective** | Contrastive / Triplet / InfoNCE (`MultipleNegativesRankingLoss`, `CosineSimilarityLoss`). | Binary Cross-Entropy or MSE on pair relevance scores. |
| **Inference Complexity** | $O(N)$ precomputation + fast ANN vector search (milliseconds over millions of items). | $O(Q \times K)$ full forward passes at query time (nothing can be precomputed). |
| **Accuracy vs. Speed** | Lower precision (compression bottleneck of a single vector), massive scale. | Higher precision (+5–15 nDCG/precision on fine-grained matching/negation), slow. |
| **Optimal Inference Role** | **Stage 1: Retrieval** (narrowing millions $\to$ top 50–100 candidates). | **Stage 2: Reranking** (precisely scoring top 50–100 candidates). |

- **Key rule:** Do not deploy a Cross-Encoder for full-corpus retrieval (latency explodes) or rely solely on a Bi-Encoder when fine-grained token-level comparison is required. Production systems combine them in a **Retrieve-then-Rerank** pipeline (see [[Recommendation Systems]]).

---

### 7. Residual Feature Injection (Embedding Conditioning)

When incorporating auxiliary features $\mathbf{f} \in \mathbb{R}^{d_f}$ (e.g., metadata, user/context signals, or side-information) into an existing or pretrained embedding $\mathbf{e} \in \mathbb{R}^D$, concatenate the inputs, pass them through an MLP that projects back to $\mathbb{R}^D$, and add the output as a **residual** before normalizing:

$$\mathbf{e}' = \operatorname{Norm}\Big(\mathbf{e} + \operatorname{MLP}\big([\mathbf{e}; \mathbf{f}]\big)\Big)$$

- **Why Residual + MLP?**
  - **Preserves Base Geometry:** The MLP only needs to learn the *incremental delta* ($\Delta \mathbf{e}$) conditioned on $\mathbf{f}$, rather than reconstructing the entire $\mathbb{R}^D$ representation from scratch.
  - **Gradient Highway:** Preserves direct gradient flow back to $\mathbf{e}$ during joint fine-tuning.
- **Initialization & Gating:**
  - **Zero-Init / Learnable Gate:** Initializing the MLP's final projection weights to zero (or multiplying by a learnable gate $\alpha$ initialized near $0$, $\mathbf{e} + \alpha \odot \Delta\mathbf{e}$) ensures $\mathbf{e}' \approx \mathbf{e}$ at step 0, preventing noisy auxiliary features from disrupting a pretrained embedding space early in training.
- **Normalization Choices ($\operatorname{Norm}$):**
  - **LayerNorm / RMSNorm:** Standard when $\mathbf{e}'$ feeds into downstream neural/Transformer layers—stabilizes activation variance and prevents norm drift.
  - **L2 Normalization ($\mathbf{e}' / \|\mathbf{e}'\|_2$):** Required when $\mathbf{e}'$ is used for **cosine-similarity retrieval or metric learning**, keeping the conditioned vector on the unit hypersphere.
- **Alternative (Multiplicative + Additive Modulation):** When side features $\mathbf{f}$ should explicitly gate/rescale dimensions of $\mathbf{e}$ (or intermediate feature maps across layers) rather than adding an MLP delta, use **[[FiLM]]** ($\mathbf{e}' = (1 + \Delta\boldsymbol{\gamma}(\mathbf{f})) \odot \mathbf{e} + \boldsymbol{\beta}(\mathbf{f})$).