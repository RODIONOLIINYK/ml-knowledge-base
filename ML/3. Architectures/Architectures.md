# Model Architectures
Part of [[Mindmap]]

Overview of machine learning model paradigms, architectural bottleneck auditing, pretrained model selection, and model-family tradeoffs.

---

### Taxonomy

- **[[Classifiers]]**: Models predicting categorical class labels ($y \in \{1, \dots, C\}$).
  - *Analytical / Generative*: LDA, QDA, Naive Bayes.
  - *Discriminative*: Logistic Regression, Support Vector Machines (SVM), Conditional Random Fields (CRF).

- **[[Regression Models]]**: Models predicting continuous numerical outcomes ($y \in \mathbb{R}$).
  - *Linear & Regularized*: Ordinary Least Squares (OLS), Ridge ($L_2$), Lasso ($L_1$), ElasticNet.
  - *Non-Linear*: Polynomial regression, Splines, Kernel methods.

- **[[Deep Learning]]**: Hierarchical neural representations learning complex non-linear patterns through layered transformations.
  - *Foundations*: [[ANN]] (Perceptron, Multi-Layer Perceptrons).
  - *Spatial / Vision*: [[CNNs]].
  - *Sequential / Recurrent*: [[RNNs]] $\to$ [[LSTM]] $\to$ [[GRU]].
  - *Attention / Foundation*: [[Transformers]] $\to$ [[BERT]].

---

### Architecture Bottlenecks Audit

Regularly review the model's architecture for **bottlenecks** where task-relevant signal is irreversibly compressed, blocked, or mismatched with the problem—eliminating a true bottleneck often drives the most substantial step-function gains (see [[Problem Formulation and Goal Discovery#3. Where the Biggest Accuracy Gains Come From|Biggest Accuracy Gains]]):

- **Representational / Information Bottlenecks**: Overly narrow latent dimensions, low-rank projections, aggressive spatial pooling/downsampling (destroying fine localization detail), or premature independent compression of interacting inputs (e.g., a Two-Tower / Bi-Encoder compressing query and item separately vs. joint token-level interaction in a Cross-Encoder).
- **Context & Routing Bottlenecks**: Insufficient receptive field in [[CNNs]], vanishing long-range memory in [[RNNs]], fixed context limits in [[Transformers]], or an inductive bias mismatched to the data modality.
- **Gradient / Optimization Bottlenecks**: Missing residual connections ([[Optimization#The Shattered Gradient Problem|shattered gradients]]), activation saturation, or missing normalization restricting effective depth.

---

### Pretrained Models & Model-Family Selection

1. **Audit Pretrained Models Before Fine-Tuning or Inference**:
   - **Pretraining data & domain**: Check the distribution, language, resolution, and preprocessing the checkpoint was trained on.
   - **Prediction type & objective**: Match the pretraining objective to your inference algorithm (e.g., a Siamese **Bi-Encoder** trained with InfoNCE excels at fast vector **retrieval**, whereas a **Cross-Encoder** trained on joint `[CLS] A [SEP] B [SEP]` pairs excels at **reranking**; see [[Embeddings and Metric Learning#6. Bi-Encoder (Siamese) vs. Cross-Encoder (Joint Encoding)|Bi-Encoder vs. Cross-Encoder]]).

2. **Deep Learning vs. Decision Trees (Modality & Sample Size)**:
   - **Unstructured data (images, text, audio)**: Deep Learning (especially fine-tuned pretrained backbones) outperforms trees at virtually any dataset size.
   - **Tabular data**: Gradient Boosted Decision Trees (**XGBoost, LightGBM, CatBoost**) strictly dominate on small-to-medium datasets ($\le 10\text{k}$ samples) because trees naturally handle uninformative features, scale/monotonic invariance, and irregular axis-aligned boundaries. Above **~50k–70k+ samples**, the gap narrows and tuned tabular DL (e.g., FT-Transformer, SAINT) can become competitive—but 70k is **not** a hard crossover threshold; GBDTs frequently remain competitive or superior even at 70k–100k+ samples with far less compute and tuning.
