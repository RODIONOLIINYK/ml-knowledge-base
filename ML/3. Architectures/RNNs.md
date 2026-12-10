# RNNs (Recurrent Neural Networks)
Part of [[Deep Learning]]

---

### Core Mechanics & Training

- **Recurrence Mechanism & Hidden State**: Recurrent Neural Networks process sequential data step-by-step using **recurrent neurons** that maintain an internal memory called the **hidden state** ($h$). Instead of treating inputs independently like a standard feedforward network, an RNN carries past context forward across time steps (e.g., word by word):
  - **Step 1 (First word, $t=1$):** The neuron receives the first input vector $x_1$ (e.g., the word embedding of the 1st word). It computes the initial hidden state $h_1$ by multiplying the input vector by the weight matrix $U$, adding a bias vector $b$ (standard linear transformation in an [[ANN]]), and wrapping everything with the $\tanh$ [[Activation Functions|activation function]]:
    $$h_1 = \tanh(U x_1 + b)$$
    *(Note: mathematically, this is equivalent to assuming an initial previous hidden state $h_0 = \mathbf{0}$, meaning $W h_0 = \mathbf{0}$).*
  - **Step 2 and subsequent steps (Next words, $t=2, 3, \dots$):** When the next word vector $x_t$ arrives, the neuron uses the previously generated hidden state $h_{t-1}$ to compute the new hidden state $h_t$. It transforms the previous hidden state using matrix $W$ ($W h_{t-1}$), transforms the current input using matrix $U$ ($U x_t$), adds them together with bias $b$, and passes the sum through $\tanh$:
    $$h_t = \tanh(W h_{t-1} + U x_t + b)$$
  - **Output Projection & Word Prediction (Comparing $h_t$ to Vocabulary):** To output a word from hidden state $h_t$, the model maps $h_t$ to vocabulary size $|V|$ using an output matrix $V$ (shape $[|V| \times d]$) and converts scores to probabilities via [[Activation Functions|Softmax]]:
    $$\mathbf{z} = V h_t + b_{out}, \quad P(\text{word}_i) = \frac{e^{z_i}}{\sum_{j=1}^{|V|} e^{z_j}}$$
    - **How comparison works:** Each row $\mathbf{v}_i$ in $V$ is a vector representing word $i$. The multiplication $\mathbf{v}_i \cdot h_t$ is a **dot product** (geometric similarity) measuring how well the current context $h_t$ aligns with word $i$.
    - **Word selection:** The predicted word is chosen greedily via $\arg\max_i P(\text{word}_i)$ or sampled probabilistically.
    - *(Note: With **Weight Tying**, $V = U^T$, directly taking dot products between $h_t$ and input word embeddings).*
  - **Memory & Computational Efficiency (and the Bottleneck):**
    - **Memory efficient (Fixed-dimensional context):** The historical context of all previous words is compressed into a **fixed-dimensional vector** ($h_t$). Regardless of whether the sequence is 5 words or 500 words long, the context representation occupies a fixed amount of memory.
    - **Context Degradation (Information Bottleneck):** Because the vector has a fixed dimension, new inputs continually compress and overwrite the hidden state. Over longer sequences, the model gradually forgets what it processed at the beginning of the sentence.
    - **Lightweight & Low Parameter Count:** RNNs rely on **parameter sharing**—the same matrices $U$ (input-to-hidden, $h \times d$), $W$ (hidden-to-hidden, $h \times h$), and bias $b$ ($h$) are reused across all time steps. Total recurrent parameters are $h^2 + hd + h$, independent of sequence length $T$ (very low compared to attention-based models).
    - **Best for Short Sequences:** Lightweight and fast, but because of context degradation and vanishing gradients, vanilla RNNs are only effective for **short sequences** ($\approx 10\text{--}20$ steps).

- **Sequence & Time-Series Data**: RNNs are designed for sequential inputs where temporal ordering matters, accommodating multiple data flows:
  - **Many-to-One:** e.g., Sentiment classification (sequence of words $\to$ single sentiment score).
  - **One-to-Many:** e.g., Image captioning (single image representation $\to$ sequence of words).
  - **Many-to-Many:** e.g., Machine translation (seq2seq) or frame-by-frame video/time-series labeling.

- **Backpropagation Through Time (BPTT)**: The standard training algorithm for RNNs, unrolling the recurrence graph across all time steps and applying the chain rule:
  - **Parameter Sharing in Gradient Calculation:** Because matrices $W$, $U$, and bias $b$ are shared across every step, the total gradient of the sequence loss with respect to $W$ is the sum of gradients at each individual step:
    $$\frac{\partial L}{\partial W} = \sum_{t=1}^{T} \left. \frac{\partial L}{\partial W} \right|_{(t)}$$
  - **Chain Rule Backwards Through Time:** To see how the loss at step $T=50$ ($L_{50}$) updates $W$ based on the earliest step (word 1), the error must propagate backwards through the entire chain of intermediate hidden states ($h_{50} \to h_{49} \to \dots \to h_1$):
    $$\frac{\partial L_{50}}{\partial h_1} = \frac{\partial L_{50}}{\partial h_{50}} \cdot \frac{\partial h_{50}}{\partial h_{49}} \cdot \frac{\partial h_{49}}{\partial h_{48}} \cdots \frac{\partial h_2}{\partial h_1} = \frac{\partial L_{50}}{\partial h_{50}} \prod_{k=2}^{50} \frac{\partial h_k}{\partial h_{k-1}}$$
  - **Formula for derivative of $W$ for word 1 (in a 50-word sequence):**
    For each step $k$, with $z_k = W h_{k-1} + U x_k + b$ and $h_k = \tanh(z_k)$, the Jacobian matrix between adjacent hidden states is:
    $$\frac{\partial h_k}{\partial h_{k-1}} = \operatorname{diag}\big(1 - h_k^2\big) \cdot W^T$$
    Therefore, the gradient contribution to $W$ at step 1 from the loss at step 50 is:
    $$\left. \frac{\partial L_{50}}{\partial W} \right|_{(1)} = \underbrace{\left( \frac{\partial L_{50}}{\partial h_{50}} \left[ \prod_{k=2}^{50} \operatorname{diag}\big(1 - h_k^2\big) W^T \right] \odot (1 - h_1^2) \right)}_{\delta_1 \text{ (error signal backpropagated 50 steps)}} \cdot \, h_0^T$$

- **Vanishing / Exploding Gradient Problem**: The direct consequence of the multiplicative chain in BPTT:
  - **Vanishing Gradients ($0.5^{50}$ intuition):** The product $\prod_{k=2}^{50} \frac{\partial h_k}{\partial h_{k-1}}$ repeatedly multiplies by $W^T$ and $\operatorname{diag}(1 - h_k^2)$. Because $\tanh'$ derivatives are $\le 1$, if the weights/eigenvalues of $W$ are around $0.5$, then over 50 steps:
    $$0.5^{49} \approx 1.77 \times 10^{-15} \approx 0$$
    The gradient arriving at the first layer becomes practically zero. The network receives no meaningful gradient signal to adjust weights for early words, making it incapable of learning long-term dependencies.
  - **Exploding Gradients:** Conversely, if the spectral radius (largest eigenvalue) of $W > 1$ (e.g. $1.5^{49} \approx 4.25 \times 10^8$), gradients grow exponentially, resulting in numerical overflow (`NaN`) and unstable updates. This is typically controlled using **gradient clipping** (see [[Optimization#6. Gradient Stabilization Mechanisms]]).

- **Evolution to [[LSTM]] and [[GRU]]**: Because vanilla RNNs suffer from vanishing gradients and context degradation from repeated matrix multiplications, modern gated architectures introduce **gates** and **additive highway paths** (such as the cell state in [[LSTM]] and update gate in [[GRU]]) so gradients and memory bypass exponential decay across long sequences.

- **Seq2Seq (Encoder–Decoder Architecture)**: An RNN-based framework (Sutskever et al., 2014; Cho et al., 2014) for **conditional sequence generation**—mapping an input sequence $X = (x_1, \dots, x_T)$ to an output sequence $Y = (y_1, \dots, y_{T'})$ where input and output lengths ($T \neq T'$) and token alignments can differ:
  - **Two Separate Networks (No Weight Sharing):** Consists of an **Encoder** RNN and a **Decoder** RNN (typically [[LSTM]] or [[GRU]]) with **independent, unshared weights** ($W_{\text{enc}} \neq W_{\text{dec}}$). Separate parameters allow each network to specialize in different languages, vocabularies, or modalities (e.g., English $\to$ French, or audio $\to$ text) and increase capacity at negligible extra compute per step. Both are trained jointly end-to-end to maximize $\log P(Y \mid X)$.
  - **Encoder & Context Vector ($\mathbf{c}$):** The encoder reads the input sequence token-by-token ($t = 1, \dots, T$) and discards intermediate outputs. Its final hidden state (and cell state in an [[LSTM]]) forms a fixed-dimensional **context vector** $\mathbf{c} = h_T$ that summarizes the entire input sequence.
  - **Decoder (Autoregressive Generation):** Initialized with the encoder's context vector ($h'_0 = \mathbf{c}$), the decoder acts as a conditional RNN language model. Starting from a `<SOS>` token, at each step $t'$ it predicts $P(y_{t'} \mid y_{<t'}, \mathbf{c})$ via [[Activation Functions|Softmax]] and feeds the generated (or ground-truth, via teacher forcing) token $y_{t'-1}$ into the next step until it emits `<EOS>`.
  - **Seq2Seq vs. Single RNN (When is each enough?):**
    - **Single RNN (Decoder-only / Language Model):** Sufficient for **next-token prediction** on a single continuous stream ($P(x_t \mid x_{<t})$) or **aligned Many-to-Many** tasks (1-to-1 step correspondence, e.g., POS tagging).
    - **Seq2Seq:** Required when the model must first read an *entire* source sequence before generating a *separate* target sequence with non-aligned reordering or differing length. This covers **translation and format transformation** (e.g., machine translation, speech-to-text, text-to-SQL), as well as **lossy/generative conditional tasks** where the output is not just the same information reformatted—such as **abstractive summarization**, **question answering / dialogue**, and **image captioning** (CNN encoder $\to$ RNN decoder).
  - **Fixed-Vector Bottleneck:** Compressing an arbitrarily long input into a single fixed-size vector $\mathbf{c}$ causes information loss on long sequences—the primary limitation that motivated **Attention** (allowing the decoder to inspect all encoder states $h_1, \dots, h_T$) and eventually [[Transformers]].
