# Activation Functions
Part of [[Mindmap]]

Activation functions introduce non-linearity into neural networks, enabling them to approximate complex, non-linear functions.

---

### Core Activation Functions

- **Sigmoid**: Squashes inputs into $(0, 1)$. Primarily used for binary classification output layers; prone to vanishing gradients in deep hidden layers.
  $$\sigma(z) = \frac{1}{1 + e^{-z}}$$

- **Tanh**: Zero-centered squashing into $(-1, 1)$. Simplifies optimization compared to sigmoid, but still saturates at extremes ($\tanh'(z) \to 0$).
  $$\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$$

- **ReLU (Rectified Linear Unit)**: Standard for hidden layers in CNNs and MLPs. Computationally cheap and does not saturate for $x > 0$, though neurons can "die" if permanently inactive ($x \le 0$).
  $$f(x) = \max(0, x)$$

- **LeakyReLU / PReLU**: Addresses dying ReLUs by allowing a small gradient $\alpha$ for negative inputs.
  $$f(x) = \max(\alpha x, x), \quad 0 < \alpha \ll 1$$

- **GELU (Gaussian Error Linear Unit)**: Probabilistic smooth non-linearity standard in modern [[Transformers]] (BERT, GPT). Weights inputs by their cumulative normal distribution value $\Phi(x)$.
  $$\text{GELU}(x) = x \cdot \Phi(x) \approx 0.5x \left(1 + \tanh\left(\sqrt{2/\pi}(x + 0.044715x^3)\right)\right)$$

- **Softmax**: Converts a vector of $K$ unnormalized logits $\mathbf{z}$ into a normalized categorical probability distribution ($\sum_{j=1}^K p_j = 1$). Standard in multi-class classification and attention mechanisms.
  $$\sigma(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$