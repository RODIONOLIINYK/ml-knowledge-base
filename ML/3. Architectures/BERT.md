# BERT
Part of [[Deep Learning]], built on [[Transformers]]

---

### Core Architecture & Pre-training

- **Bidirectional Encoder Architecture**: Stacks Transformer encoder layers where self-attention attends unrestrictedly to both left and right context across all tokens and layers (unlike causal, left-to-right decoder models).
- **Pre-training — Masked Language Model (MLM)**: Masks 15% of input tokens (80% replaced with `[MASK]`, 10% random token, 10% kept unchanged). The model predicts the original token IDs via cross-entropy loss, learning bidirectional representations.
- **Pre-training — Next Sentence Prediction (NSP)**: Binary classification task predicting whether sentence B directly follows sentence A ($y \in \{0, 1\}$), conditioning representations on inter-sentence discourse relationships.
- **Fine-tuning for [[Classifiers]]**: Replaces pre-training projection heads with task-specific linear heads over the `[CLS]` token (for sentence classification) or token embeddings (for sequence tagging/NER), updating all weights end-to-end with small learning rates ($\approx 2 \cdot 10^{-5}$).
- **Special Tokens (`[CLS]`, `[SEP]`, `[MASK]`)**: Reserved non-text tokens injected into input sequences to control information flow, architecture routing, and pre-training objectives:
  - `[CLS]` (Classification): Prepend at index 0. In a bidirectional encoder, self-attention allows this position to attend to all tokens across all layers, soaking up sequence-wide meaning. In fine-tuning, its final vector is fed directly into a linear classification head for sentence-level tasks ([[Classifiers]]) without needing pooling over variable token lengths.
  - `[SEP]` (Separator): Marks segment boundaries (e.g. `[CLS] Premise [SEP] Hypothesis [SEP]`). Works with segment embeddings (token type IDs: 0 vs 1) so attention heads distinguish sentence boundaries in pair tasks (QA, NLI, NSP).
  - `[MASK]`: Used exclusively during Masked Language Model (MLM) pre-training to hide tokens so the model predicts them using bidirectional context. It is never present during fine-tuning or inference (the 80/10/10 masking rule prevents the model from over-relying on `[MASK]` embeddings).
  - `[PAD]` & `[UNK]`: `[PAD]` equalizes sequence lengths in mini-batches for GPU matrix operations, neutralized by an attention mask ($-\infty$ pre-softmax). `[UNK]` catches characters outside the WordPiece vocabulary.
