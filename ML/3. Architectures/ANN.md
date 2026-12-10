# ANN (Artificial Neural Networks)
Part of [[Deep Learning]]

---

### Core Concepts

- **Perceptron / Artificial Neuron**: The elementary processing unit. Computes a linear combination of input features with learned weights and bias, then passes the scalar through an activation function:
  $$z = \mathbf{w}^T \mathbf{x} + b, \quad a = f(z)$$

- **Multi-Layer Perceptron (MLP)**: A feedforward neural network comprising an input layer, one or more hidden layers with non-linear activation functions, and an output layer. Acts as a universal function approximator.

- **Forward Propagation**: Sequential layer-by-layer computation of linear transformations and activations from input $\mathbf{x}$ to final output $\hat{\mathbf{y}}$, used to compute the task loss $\mathcal{L}(\hat{\mathbf{y}}, \mathbf{y})$.

- **Backpropagation**: Backward pass applying the multivariable calculus chain rule from the loss function through layers to compute partial gradients $\frac{\partial \mathcal{L}}{\partial \mathbf{W}}$ and $\frac{\partial \mathcal{L}}{\partial \mathbf{b}}$ for gradient descent.

- **Non-Linearities & Optimization**:
  - Activation functions: [[Activation Functions]] (ReLU, GELU, Sigmoid).
  - Loss & Optimizers: [[Loss Functions]], [[Optimization]] (AdamW, Muon, SGD).
