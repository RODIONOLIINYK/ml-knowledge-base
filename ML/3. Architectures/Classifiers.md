# Classifiers
Part of [[Architectures]]

There are many approaches that can be used to classify data, including analytical methods and methods based on backpropagation.

---

### Discriminative vs. Generative Classifiers

All classification algorithms fall into two broad philosophical categories:

1. **Discriminative Models**:
   - Model the conditional probability $P(Y \mid X)$ directly or learn an explicit decision boundary to separate classes.
   - They do not care how the data was generated; their sole objective is to distinguish Class A from Class B.
   - Examples: **Logistic Regression**, **SVM**, **[[Deep Learning]]**, and **CRF**.

2. **Generative Models**:
   - Model the joint distribution $P(X, Y) = P(X \mid Y) P(Y)$.
   - They learn how each class generates its features (e.g. assuming features for class A follow a Gaussian distribution).
   - They then use Bayes' Theorem to determine which class most likely generated a given test sample.
   - Because they model the actual data distribution, they can also generate synthetic samples.
   - Examples: **LDA** and **QDA** (analytical Gaussian models), Naive Bayes, Gaussian Mixture Models (GMMs).

---

### Classification Architectures

#### Generative / Analytical Models
- **LDA (Linear Discriminant Analysis)**: Assumes class-conditional Gaussian distributions $\mathcal{N}(\boldsymbol{\mu}_k, \boldsymbol{\Sigma})$ with a **shared covariance matrix** $\boldsymbol{\Sigma}$. Derives optimal linear decision boundaries analytically via Bayes' rule without backpropagation.
- **QDA (Quadratic Discriminant Analysis)**: Assumes class-conditional Gaussians with **class-specific covariance matrices** $\boldsymbol{\Sigma}_k$, yielding curved quadratic decision boundaries.
- **Naive Bayes**: Assumes conditional independence among features given the class label: $P(X \mid Y) = \prod_{j=1}^D P(X_j \mid Y)$. Extremely fast and effective for high-dimensional text classification.

#### Discriminative Models
- **Logistic Regression**: Linear model mapped through a sigmoid ($\sigma(z)$) or softmax to output class posterior probabilities $P(Y \mid X)$, trained by minimizing Binary/Categorical Cross-Entropy (see [[Loss Functions]]).
- **SVM (Support Vector Machine)**: Maximizes the geometric margin $\frac{2}{\|\mathbf{w}\|}$ separating classes while penalizing margin violations using [[Loss Functions#Hinge Loss (SVM Margin Loss)|Hinge Loss]]. Kernel functions (RBF, polynomial) project non-linear data into high-dimensional separable spaces.
- **CRF (Conditional Random Fields)**: Discriminative sequence classifier modeling joint label sequences $P(\mathbf{Y} \mid \mathbf{X})$ via combined emission (token-label) and transition (label-label) potentials, avoiding label-bias in tasks like NER.
- **[[Deep Learning]]**: Stacked parameterized neural representations ([[ANN]], [[CNNs]], [[Transformers]]) learning complex non-linear classification boundaries via gradient-based backpropagation.

