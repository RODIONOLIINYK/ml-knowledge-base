# Deep Learning Architectures
Part of [[Architectures]]

Deep learning architectures learn hierarchical feature representations through stacked layers of parameterized non-linear transformations.

---

### Architectural Families

- **[[ANN]] / MLP (Multi-Layer Perceptron)**: Foundational fully-connected feedforward networks mapping vectors via stacked linear transformations and non-linear [[Activation Functions|activation functions]].

- **[[CNNs]] (Convolutional Neural Networks)**: Vision architectures applying local parameterized kernels with weight sharing (translation equivariance) and pooling, vastly reducing parameters compared to MLPs.

- **Recurrent / Sequential Models**:
  - **[[RNNs]]**: Maintains a recurrent hidden state vector ($h_t$) over sequential steps; limited by exponential vanishing/exploding gradients.
  - **[[LSTM]]**: Gated architecture introducing an additive cell state ($c_t$) and 3 multiplicative gates (forget, input, output) to preserve gradients over long sequences.
  - **[[GRU]]**: Gated variant simplifying LSTM into a single hidden state ($h_t$) using 2 gates (reset, update), reducing compute while retaining long-range memory.

- **Attention & Foundation Models**:
  - **[[Transformers]]**: Fully parallelized architecture replacing recurrence with multi-head self-attention, cross-attention, and position-wise feedforward networks.
  - **[[BERT]]**: Bidirectional Transformer encoder pretrained on Masked Language Modeling (MLM) and Next Sentence Prediction (NSP) for contextual sequence representations and [[Classifiers|classification]].
