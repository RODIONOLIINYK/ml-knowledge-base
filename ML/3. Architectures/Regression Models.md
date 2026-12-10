# Regression Models
Part of [[Architectures]]

Regression models predict continuous numerical target variables ($y \in \mathbb{R}$) from input feature vectors $\mathbf{x} \in \mathbb{R}^D$.

---

### Core Regression Architectures

- **Simple & Multiple Linear Regression**: Models linear relationships $\hat{y} = \mathbf{w}^T \mathbf{x} + b$.
  - Optimized analytically via [[Loss Functions#Ordinary Least Squares (OLS)|Ordinary Least Squares (OLS)]] or iteratively using gradient descent with Mean Squared Error ([[Loss Functions#Mean Squared Error (MSE / L2 Loss)|MSE]]).

- **Polynomial Regression**: Captures non-linear curves by projecting input features into polynomial powers:
  $$\hat{y} = w_0 + w_1 x + w_2 x^2 + \dots + w_d x^d$$
  *(Can rapidly [[Overfitting and Generalization|overfit]] as degree $d$ grows).*

- **Ridge Regression ($L_2$ Regularization)**: Adds squared weight penalty to MSE:
  $$\mathcal{L}_{\text{Ridge}} = \text{MSE} + \lambda \|\mathbf{w}\|_2^2 = \frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^D w_j^2$$
  - Shrinks weights smoothly toward zero, mitigating multicollinearity and reducing model variance without dropping features.

- **Lasso Regression ($L_1$ Regularization)**: Adds absolute weight penalty to MSE:
  $$\mathcal{L}_{\text{Lasso}} = \text{MSE} + \lambda \|\mathbf{w}\|_1 = \frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^D |w_j|$$
  - Drives non-informative feature weights strictly to **zero**, acting as built-in feature selection.

- **ElasticNet**: Combines $L_1$ and $L_2$ penalties to balance sparsity with stability when features are strongly correlated:
  $$\mathcal{L}_{\text{ElasticNet}} = \text{MSE} + r \lambda \|\mathbf{w}\|_1 + \frac{1 - r}{2} \lambda \|\mathbf{w}\|_2^2$$

