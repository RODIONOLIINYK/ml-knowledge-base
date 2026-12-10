# FiLM (Feature-wise Linear Modulation)
Part of [[Mindmap]]

**FiLM** (Perez et al., AAAI 2018) is a general-purpose neural conditioning mechanism that dynamically modulates a network's intermediate activations via a **feature-wise affine transformation** (channel-wise scale and shift) predicted from an external conditioning signal (e.g., text prompt, diffusion timestep, task/user metadata, or robot state).

---

### 1. Core Formulation

A **FiLM generator** maps conditioning input $\mathbf{z}_i$ to per-channel scale ($\boldsymbol{\gamma}_i$) and shift ($\boldsymbol{\beta}_i$) parameters, and the **FiLM layer** modulates each feature/channel $\mathbf{F}_{i,c}$ of sample $i$:

$$\boldsymbol{\gamma}_i = f(\mathbf{z}_i), \quad \boldsymbol{\beta}_i = h(\mathbf{z}_i)$$

$$\operatorname{FiLM}(\mathbf{F}_{i,c} \mid \gamma_{i,c}, \beta_{i,c}) = \gamma_{i,c} \mathbf{F}_{i,c} + \beta_{i,c}$$

In vector/tensor form (broadcast identically across spatial dimensions $H \times W$ in [[CNNs]] or token positions $N$ in [[Transformers]]):

$$\mathbf{F}'_i = \boldsymbol{\gamma}_i \odot \mathbf{F}_i + \boldsymbol{\beta}_i$$

- **Multiplicative Control ($\gamma$):** Dynamically amplifies, suppresses/mutes ($\gamma \approx 0$), or negates ($\gamma < 0$) specific feature channels depending on context. Ablations in Perez et al. show models rely much more heavily on $\gamma$ than on $\beta$.
- **Additive Shift ($\beta$):** Applies a context-dependent per-channel bias offset (shifting pre-activation thresholds, e.g., before ReLU).
- **Parameter Efficiency:** Requires only $2C$ modulation parameters per layer regardless of spatial resolution ($H \times W$) or sequence length ($N$).

---

### 2. Why FiLM Beats Simple Concatenation

As formalized by Dumoulin et al. (*Feature-wise Transformations*, Distill 2018), passing concatenated inputs $[\mathbf{x}; \mathbf{z}]$ through a linear layer decomposes into block matrix multiplication:

$$W \begin{bmatrix} \mathbf{x} \\ \mathbf{z} \end{bmatrix} = \begin{bmatrix} W_x & W_z \end{bmatrix} \begin{bmatrix} \mathbf{x} \\ \mathbf{z} \end{bmatrix} = W_x \mathbf{x} + \underbrace{W_z \mathbf{z}}_{\text{shift only } \beta(\mathbf{z})}$$

- **Concatenation = Conditional Biasing Only:** A single linear/conv layer over concatenated features can only add a context-dependent bias; it cannot directly gate or rescale individual feature channels multiplicatively.
- **Direct Multiplicative Interaction:** FiLM injects second-order multiplicative interactions ($\gamma(\mathbf{z}) \odot \mathbf{F}$) directly at multiple network depths, acting as a lightweight conditional feature switch/filter without increasing sequence length or spatial channels.

---

### 3. Practical Implementation: Initialization & Placement

- **Identity / Zero-Init Parameterization (`1 + Δγ`):** Parameterize the scale residually around $1$:
  $$\mathbf{F}'_i = (1 + \Delta\boldsymbol{\gamma}_i) \odot \mathbf{F}_i + \boldsymbol{\beta}_i$$
  and **zero-initialize** the final linear projection of the FiLM generator so $\Delta\boldsymbol{\gamma} = \mathbf{0}, \boldsymbol{\beta} = \mathbf{0}$ at step 0. Every FiLM layer begins as an exact **identity mapping**, stabilizing deep training and preserving pretrained representations during fine-tuning.
- **Layer Placement:** Typically placed immediately **after normalization** (with the norm layer's static learnable affine weights disabled to avoid redundancy) and **before the non-linearity** (ReLU/GELU), though Perez et al. demonstrated FiLM also works when decoupled from normalization inside ResBlocks.

---

### 4. Unifying Family & Modern Variants

Many prominent conditioning layers across vision, diffusion, and Transformers are special cases or extensions of FiLM:

- **Conditional BatchNorm (CBN) / AdaIN (Huang & Belongie, 2017):** Replaces fixed normalization affine parameters with context- or style-predicted $(\gamma, \beta)$ inside BatchNorm or InstanceNorm (neural style transfer, StyleGAN).
- **AdaGN (Adaptive Group Normalization — Dhariwal & Nichol, 2021):** Applies FiLM inside GroupNorm in diffusion U-Net ResBlocks to inject timestep $t$ and class label $y$:
  $$\operatorname{AdaGN}(\mathbf{h}, \mathbf{y}) = \mathbf{y}_s \odot \operatorname{GroupNorm}(\mathbf{h}) + \mathbf{y}_b$$
- **AdaLN-Zero (Peebles & Xie, 2023 — Diffusion Transformers / DiT):** Applies FiLM inside LayerNorm and adds a per-channel residual gate $\boldsymbol{\alpha}$. A zero-initialized conditioning MLP predicts 6 vectors per block ($\boldsymbol{\gamma}_1, \boldsymbol{\beta}_1, \boldsymbol{\alpha}_1, \boldsymbol{\gamma}_2, \boldsymbol{\beta}_2, \boldsymbol{\alpha}_2$), making each block an identity function at step 0 ($\boldsymbol{\alpha} = \mathbf{0}$):
  $$\mathbf{h} = \mathbf{x} + \boldsymbol{\alpha}_1 \odot \operatorname{Attention}\!\Big((1 + \boldsymbol{\gamma}_1) \odot \operatorname{LayerNorm}(\mathbf{x}) + \boldsymbol{\beta}_1\Big)$$
- **SPADE (Spatially-Adaptive Denormalization — Park et al., 2019):** Removes FiLM's global broadcast constraint by predicting spatially varying tensors $\boldsymbol{\gamma}, \boldsymbol{\beta} \in \mathbb{R}^{C \times H \times W}$ pixel-by-pixel from a semantic layout/segmentation mask.

---

### 5. Comparison of Conditioning Mechanisms

| Mechanism | Operation | Conditioning Scope | Compute / Param Cost | Best Use Cases |
| :--- | :--- | :--- | :--- | :--- |
| **Concatenation + Linear** | $W_x \mathbf{x} + W_z \mathbf{z}$ | Additive shift only | $\mathcal{O}(C \cdot d_z)$ | Simple tabular/early fusion where linear bias suffices. |
| **[[Embeddings and Metric Learning#7. Residual Feature Injection (Embedding Conditioning)\|Residual Feature Injection]]** | $\operatorname{Norm}(\mathbf{e} + \operatorname{MLP}([\mathbf{e}; \mathbf{f}]))$ | Non-linear additive delta | $\mathcal{O}((D + d_f) D)$ | Conditioning a single fixed embedding vector with metadata/side features. |
| **FiLM / AdaGN / AdaLN** | $(1 + \Delta\boldsymbol{\gamma}(\mathbf{z})) \odot \mathbf{F} + \boldsymbol{\beta}(\mathbf{z})$ | Global channel-wise scale & shift | $\mathcal{O}(d_z C)$ generator; $2C$ modulation params | Global context: diffusion timesteps, style, task instructions, robotics policies, multimodal VQA. |
| **[[Transformers#Cross-Attention (Conditioning & External Context)\|Cross-Attention]]** | $\operatorname{Softmax}(Q K_z^T / \sqrt{d_k}) V_z$ | Fine-grained token-to-token routing | $\mathcal{O}(N_q N_c d)$ | Variable-length/spatial conditioning: text-to-image alignment, seq2seq, target-to-history ranking. |
| **HyperNetworks** | $W(\mathbf{z})\mathbf{x}$ | Generates full layer weights | $\mathcal{O}(C_{\text{in}} C_{\text{out}})$ | Extreme task adaptation; rarely needed when FiLM suffices. |

- **Key Limitation (Global Broadcast Bottleneck):** Standard FiLM broadcasts the same $(\gamma_{i,c}, \beta_{i,c})$ across all spatial locations or tokens, so it cannot route distinct parts of a complex conditioning sequence to specific patches/tokens on its own. Modern generative models (e.g., DiTs, Stable Diffusion) therefore **combine both**: **FiLM / AdaLN-Zero** for global conditioning (timestep, pooled prompt/class) and **Cross-Attention** (or **SPADE**) for fine-grained token/spatial alignment.
