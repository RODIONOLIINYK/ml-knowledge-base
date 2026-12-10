# Transformers
Part of [[Deep Learning]]

---

### Core Components & Mechanics

- **Architecture Overview**: The Transformer processes tokens entirely in parallel, alternating between **Multi-Head Attention** (inter-token context mixing) and **Feed-Forward Blocks** (token-wise non-linear feature transformation / key-value memory). Each sub-block uses a **residual connection** and **Layer Normalization** ($x + \text{SubLayer}(\text{Norm}(x))$), preserving gradient flow across deep networks and eliminating the recurrent bottlenecks of [[RNNs]].

- **Scaled Dot-Product Attention ($Q, K, V$)**:
  Given packed sequence representations, linear projections generate Queries ($Q$), Keys ($K$), and Values ($V$):
  $$Q = X W_Q, \quad K = X W_K, \quad V = X W_V$$
  The attention weights represent similarity between Queries and Keys, scaled by $\sqrt{d_k}$ to prevent the dot products from growing excessively large in high dimensions (which would push softmax into regions with vanishingly small gradients):
  $$\operatorname{Attention}(Q, K, V) = \operatorname{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$
  *(where $M$ is an optional causal attention mask with $-\infty$ above the diagonal to prevent attending to future tokens during autoregressive generation).*

  ![[Screenshot 2026-10-24 at 14.48.17.png|598]]

- **Multi-Head Attention (MHA)**:
  Instead of performing a single attention function with dimension $d_{\text{model}}$, MHA projects queries, keys, and values $h$ times with different learned linear projections to dimensions $d_k = d_v = d_{\text{model}} / h$:
  $$\operatorname{MultiHead}(Q, K, V) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h) W^O, \quad \text{where } \text{head}_i = \operatorname{Attention}(Q W_i^Q, K W_i^K, V W_i^V)$$
  - Each head attends to information from different representation subspaces (e.g. syntactic agreement, coreference, semantic relations) independently in parallel on GPUs.
  - **What $V$ Represents (Content Payload vs. Context Vector / QK vs. OV Circuits)**:
    - *Value ($V$) vs. Attention Output ($Z$)*: $Q$ and $K$ only determine routing weights $\alpha_{ij}$ (*where* to attend; Query = search term, Key = index/label), while **$V$ carries the per-token extractable content payload** (*what* to retrieve/write). Crucially, $V = X W_V$ is **not** the weighted sum—each $v_j$ is an individual token's projected feature vector *before* aggregation. The **attention output (context vector)** $z_i = \sum_j \alpha_{ij} v_j$ is the weighted sum of those $V$ vectors, which is then projected back to $d_{\text{model}}$ via $W^O$ and **added** to the residual stream $x_i$ via the residual connection rather than overwriting it:
      $$x_i' = x_i + \sum_{m=1}^{h} \sum_{j=1}^{N} \alpha_{ij}^{(m)} \left(v_j^{(m)} W_m^O\right), \quad v_j^{(m)} = \operatorname{Norm}(x_j) W_m^V$$
      *(In circuit terms: $W_m^Q, W_m^K$ form the **QK circuit** deciding the attention pattern, while $W_m^V W_m^O$ forms the **OV circuit** mapping source token content into an additive delta written onto the destination token's residual stream).*
    - *Why Project $X \to V = X W_V$ (Instead of Using Raw $X$)*:
      - **Decouples matching from content**: separates indexing features ($W_Q, W_K$) from transmitted payload features ($W_V$); otherwise $Q = K = V = X$.
      - **Feature filtering**: extracts task-relevant directions from the generalist hidden state $x_j$ (which packs syntax, semantics, position, etc.) and suppresses irrelevant noise.
      - **Multi-head specialization**: each head's independent $W_m^V$ extracts a distinct feature subspace (e.g. syntax, sentiment, entity relations) from the same input state.
      - **Dimensionality control**: $W_m^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$ compresses $d_{\text{model}} \to d_v$ (typically $d_{\text{model}}/h$, e.g. $512 \to 64$) for efficient aggregation before $W^O$ projects back.
    - *Does $W_V$ Talk to $Q$? (Forward Pass vs. Training)*:
      - **Forward pass (per-layer independence)**: Within a layer, $W_V$ is completely blind to $Q$—$Q, K, V$ are computed in parallel via static linear projections of $X$, and only *after* $V$ is formed do the $Q, K$ weights $\alpha_{ij}$ gate and blend it. *(Across layers, earlier heads' routing still shapes the residual stream $X$ fed into deeper $W_V$ matrices.)*
      - **Training (co-adaptation)**: $W_Q, W_K, W_V, W_O$ synchronize through shared backpropagation gradients across the multiplicative coupling $A(Q, K) \cdot V W^O$—each layer's $W_V$ learns to extract the exact features downstream tokens need when routed by $W_Q, W_K$ (early layers tend to extract local/syntactic features; deeper layers extract higher-level semantic/relational concepts).

#### Softmax Attention (Properties, Bottlenecks & Alternatives)
- **Mechanics**: Standard scaled dot-product attention is **soft attention**: it applies row-wise [[Activation Functions|Softmax]] over query–key logits $s_{ij} = \frac{q_i^T k_j}{\sqrt{d_k}}$ to assign a continuous probability weight to every Value and blend them into a context vector:
  $$o_i = \sum_{j=1}^{N} \alpha_{ij} v_j, \quad \alpha_{ij} = \frac{\exp(s_{ij})}{\sum_{l=1}^{N} \exp(s_{il})}$$
- **Core Mathematical Properties**:
  - *Soft vs. Hard Attention*: Unlike **hard attention** (which stochastically selects a single discrete Value $o_i = v_{s_i}$ and ignores the rest—non-differentiable, requiring RL / policy gradients), **soft attention** weights *all* Values continuously ($\alpha_{ij} \in (0, 1), \sum_j \alpha_{ij} = 1$), keeping the entire operation smooth and end-to-end differentiable via standard backpropagation.
  - *Convex Combination & Sharp Focus*: Strictly positive weights ($\alpha_{ij} > 0, \sum_j \alpha_{ij} = 1$) make each output a convex combination of values; exponential amplification acts as a differentiable `argmax`, enabling sharp token routing and strong **associative recall** (needle-in-a-haystack retrieval).
  - *Variance Scaling ($\frac{1}{\sqrt{d_k}}$)*: For unit-variance $q, k$, $\operatorname{Var}(q^T k) = d_k$; scaling restores unit variance so logits do not saturate Softmax into vanishing-gradient regions.
  - *Shift Invariance*: $\operatorname{Softmax}(s - c) = \operatorname{Softmax}(s)$ for any constant $c$, enabling numerically stable computation via max-subtraction ($s_{ij} - \max_l s_{il}$).
- **Bottlenecks & Failure Modes**:
  - *Quadratic Scaling*: Computing $QK^T$ and weighting $V$ costs $\mathcal{O}(N^2 d)$ compute and $\mathcal{O}(N^2)$ naive memory for the $N \times N$ attention matrix—the non-linear Softmax prevents reordering $(QK^T)V$ into $Q(K^T V)$.
  - *KV Cache Memory Wall*: Autoregressive decoding caches past $K, V$ states ($\mathcal{O}(N d)$ per layer), making long-context generation memory-bandwidth bound on GPU HBM.
  - *Attention Sinks*: Because weights must sum to $1$, queries with no relevant context dump excess probability mass onto initial tokens (e.g. `BOS`), requiring those tokens to be retained during sliding-window eviction (StreamingLLM).
- **Hardware Optimization — FlashAttention**: Preserves exact Softmax output while reducing HBM memory from $\mathcal{O}(N^2)$ to $\mathcal{O}(N)$ via block **tiling** in on-chip SRAM and **online softmax** (tracking running row max and normalization denominator) without materializing the $N \times N$ matrix in HBM (compute remains $\mathcal{O}(N^2 d)$).
- **Key Alternatives**:
  - *Linear Attention*: Replaces $\exp(q^T k)$ with kernel feature maps $\phi(q)^T \phi(k)$, exploiting associativity $\phi(Q)(\phi(K)^T V)$ for $\mathcal{O}(N d^2)$ time and constant $\mathcal{O}(d^2)$ recurrent state, trading off sharp associative recall.
  - *Sigmoid Attention*: Replaces row-wise Softmax with element-wise $\sigma\!\left(\frac{QK^T}{\sqrt{d_k}} + b\right)$ (with $b \approx -\ln N$ to stabilize initial norms), removing global sum-to-1 coupling—eliminating attention sinks and simplifying tiled kernels (FlashSigmoid).

#### Cross-Attention (Conditioning & External Context)
- Unlike Self-Attention (where $Q, K, V$ all originate from the same sequence $X$), **Cross-Attention** asymmetrically connects two distinct sequences or modalities (e.g. Decoder attending to Encoder memory $H_{\text{enc}}$ in Seq2Seq, text prompts conditioning diffusion models, or a candidate item attending to user history in [[Recommendation Systems]]):
  $$Q = X_{\text{dec}} W_Q, \quad K = H_{\text{enc}} W_K, \quad V = H_{\text{enc}} W_V$$
- The target sequence supplies the **Queries ($Q$)**, while the external source/context supplies the **Keys ($K$)** and **Values ($V$)**, with complexity $\mathcal{O}(N_{\text{query}} \cdot N_{\text{context}})$.
- For lightweight **global** conditioning (e.g., diffusion timesteps, class/task vectors) without token-level routing overhead, Transformers commonly use **[[FiLM]]** via **AdaLN / AdaLN-Zero** alongside Cross-Attention.

#### Attention Biases (Cross/Pairwise Bias & Bilinear Bias)
- **Additive Attention Bias in Self-Attention**: Instead of computing attention weights solely from token-level dot products, an explicit bias matrix $B \in \mathbb{R}^{N \times N}$ (or per-head $B^{(h)}$) is added to the pre-softmax logits:
  $$\operatorname{Attention}(Q, K, V) = \operatorname{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + B + M\right) V$$
  - Adding $B$ **before Softmax** scales attention probabilities multiplicatively ($\exp(s_{ij} + b_{ij}) = \exp(s_{ij}) \exp(b_{ij})$), allowing structural, spatial, or external signals to smoothly amplify or suppress token-to-token routing.
- **Cross-Feature / Pairwise Bias in Self-Attention**: When $B$ is derived from **external context, cross-modal features, or 2D pairwise/edge representations** rather than 1D token positions (like ALiBi or T5 relative bias), it acts as a cross-attention/relational bridge inside self-attention:
  - *Pairwise / Edge Bias* (e.g. **AlphaFold** Evoformer/Pairformer *pair bias*, **Graphormer** spatial/edge bias): A 2D pair/edge representation $Z_{ij}$ is linearly projected into per-head scalar biases ($B_{ij}^{(h)} = Z_{ij} w^{(h)}$), letting structural or relational constraints directly steer how 1D sequence tokens attend to each other.
  - *Cross-Modal / Context Bias*: External alignment signals (e.g. spatial proximity between modalities or retrieval/context priors) bias self-attention logits without requiring a separate cross-attention block.
- **Bilinear Attention Bias**:
  - Standard dot-product attention $q_i^T k_j = x_i^T (W_Q W_K^T) x_j$ is itself a low-rank **bilinear form** ($d_k \ll d_{\text{model}}$). A **bilinear attention bias** explicitly adds a learned bilinear interaction term over auxiliary, geometric, or token features $(\phi_i, \psi_j)$ to the pre-softmax logits:
    $$e_{ij} = \frac{q_i^T k_j}{\sqrt{d_k}} + \underbrace{\phi_i^T W_B \psi_j}_{\text{bilinear bias}}$$
  - **Full-rank ($W_B \in \mathbb{R}^{d_1 \times d_2}$)**: Captures arbitrary second-order cross-feature interactions across distinct feature spaces (like Luong multiplicative attention $q^T W k$), at $\mathcal{O}(d_1 d_2)$ parameters per head.
  - **Low-rank factorized ($W_B \approx U V^T$)**: Factorizes $W_B$ into $U \in \mathbb{R}^{d_1 \times r}$ and $V \in \mathbb{R}^{d_2 \times r}$ to cut memory and parameter cost while retaining expressive cross-feature/geometric bias (used in Bilinear Attention Networks and 3D/spatial encodings like RayPE).

- **Positional Encoding**:
  Because Self-Attention is permutation-equivariant (it has no inherent notion of word order), token order is injected via positional encodings added to input embeddings:
  $$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$
  - **Properties**: Sinusoidal functions have an infinite continuous domain, are bounded in $[-1, 1]$, and allow the model to learn to attend by relative positions because $PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$. (Modern variants often use Rotary Position Embeddings / RoPE).

- **Feed-Forward Block (MLP)**:
  Position-wise network applied identically and independently to each token vector:
  $$\operatorname{FFN}(x) = \sigma(x W_1 + b_1) W_2 + b_2$$
  - Typically expands the hidden dimension by $4\times$ ($d_{\text{ff}} = 4 d_{\text{model}}$) using GELU or SwiGLU [[Activation Functions|activation]].
  - Functions as an associative key-value memory: early layers assemble local entities, middle layers retrieve factual/semantic knowledge, and later layers refine predictions for the next token.

- **Tokenizer**: Converts text into subword token IDs. We don't use pure word-level tokenization (leads to massive vocabulary, huge embedding matrices, and frequent OOV/`[UNK]` errors) or pure character-level tokenization (explodes sequence length, which is disastrous given Self-Attention's $\mathcal{O}(N^2)$ complexity). Instead, modern Transformers use **subword tokenization**, primarily **Byte Pair Encoding (BPE)**:
  - **Vocabulary Training**: Starts with all unique characters/bytes (base vocabulary, which is usually **256 bytes**, from which if we talk about UTF-8 encoding we can compose any possible symbol, **for example Emoji (Ninja) consists of 4 bytes** `[240, 159, 151, 183]`, by doing so we keep base vocabulary concise, because if we use unicode encoding we would have 140 000 tokens as the base vocabulary). The algorithm iteratively counts frequencies of adjacent token pairs across the corpus (**training dataset which can be separate from the one used for model pre-training**), selects the most frequent pair, merges it into a new token, adds it to the vocabulary, and logs it into an ordered **merge table**. This repeats until reaching the predefined `vocab_size` hyperparameter.
  - **Token Retention**: Previously generated subwords (like `'pi'`) and base characters are **never deleted**. The vocabulary is strictly additive. Intermediate tokens must remain in the dictionary so words containing them without subsequent letters (e.g. `"pie"`) can still be encoded, while base characters ensure zero OOV errors.
  - **Inference / Encoding**: The tokenizer stores the vocabulary and the ordered **merge rules** (ranked by training frequency). When encoding a word, it splits it into characters and iteratively merges the adjacent pair that has the **highest rank (lowest index) in the merge table** across the current sequence, repeating until no pairs match any merge rule. (Note: unlike greedy left-to-right prefix matching like WordPiece, BPE merges based on global pair priority in the merge table, not position).
  - **Special Tokens**: Reserved IDs never split by the tokenizer, used to control execution flow, batching, and model modes:
    - **Control & Batching**: `BOS`/`EOS` (`<s>`, `</s>`, `<|endoftext|>`) define sequence boundaries and signal autoregressive decoders to stop generation; `PAD` equalizes sequence lengths in mini-batch tensors (neutralized via $-\infty$ attention mask); `UNK` acts as an out-of-vocab fallback.
    - **Chat Templates / Roles**: Delimiters like `<|im_start|>user<|im_end|>` separate conversational turns (System, User, Assistant), structuring multi-turn context and preventing prompt injection.
    - **Thinking Tokens**: Delimiters like `<think>` and `</think>` (used in reasoning models like DeepSeek-R1) isolate the model's internal Chain-of-Thought scratchpad from the final response, enabling RL to reward intermediate reasoning paths before emitting the visible answer.
    - **Tool Calling & Multimodal**: Tokens like `<tool_call>`, `</tool_call>`, or `<image>` denote structured execution blocks for external APIs/interpreters or mark where vision encoder patch vectors are spliced into the token sequence.

#### N-Gram Embedding Lookups (Conditional Memory)
- **Motivation (Offloading Static Pattern Reconstruction):** Standard Transformers lack a native static lookup primitive—early Self-Attention and MLP layers must burn FLOPs and effective depth repeatedly reconstructing local multi-token phrases, named entities, idioms, and boilerplate code (e.g. `"New York City"`, `"import numpy as np"`). N-gram lookup tables introduce **conditional memory** (a third scaling axis alongside dense compute and MoE conditional compute): adding billions of sparse embedding parameters accessed in $\mathcal{O}(1)$ time at near-zero FLOP cost, freeing attention heads for long-range context and MLPs for reasoning.
- **How Short N-Gram Lookups Work ($2\text{–}4$ Tokens):** Because storing an exact table for all $|V|^n$ combinations is intractable ($10^5$ vocab $\to 10^{15}$ trigrams), architectures compress the lookup space in three main ways:
  - **Multi-Head Hashed Tables + Context Gating (DeepSeek *Engram*, 2026):** Normalizes/canonicalizes token IDs (merging case/whitespace/accent variants, shrinking effective vocab by $\approx 23\%$), extracts suffix $2$- and $3$-grams, hashes each with $K$ independent hash heads into prime-sized embedding tables (amortizing collisions), and fuses the retrieved vector $\mathbf{e}_t$ into the hidden state $\mathbf{h}_t$ via a **context-aware scalar gate** to suppress hash collisions or polysemy:
    $$\alpha_t = \sigma\!\left(\frac{\operatorname{RMSNorm}(\mathbf{h}_t)^\top \operatorname{RMSNorm}(\mathbf{W}_K \mathbf{e}_t)}{\sqrt{d}}\right), \quad \tilde{\mathbf{v}}_t = \alpha_t \cdot (\mathbf{W}_V \mathbf{e}_t)$$
  - **Decoupled Input N-Gram Vocabularies (*Over-Tokenized Transformers / Over-Encoding*, Huang et al., 2025):** Decouples input and output vocabularies—keeps the LM output head compact while scaling a sparse hierarchical input $n$-gram table (typically $2\text{–}4$-grams) to millions of entries, yielding log-linear loss reductions with zero extra dense FLOPs.
  - **Latent N-Grams (*N-Grammer*, Roy et al., 2022):** Applies Product Quantization (PQ) to map token embeddings into compact discrete latent codes before looking up latent bigrams in a trainable table.
- **Systems Advantage (Deterministic Offloading):** Unlike MoE routers (which depend on runtime activations), N-gram table addresses depend **strictly on input token IDs**—enabling asynchronous prefetching of multi-gigabyte tables from host CPU DRAM / NVMe (often quantized to 4-bit) with minimal latency overhead.

- **Parallelization vs [[RNNs]]**: [[RNNs]] and [[LSTM]] process sequential inputs sequentially step-by-step ($t_1 \to t_2 \to \dots \to t_N$), creating a hard sequential dependency where step $t$ cannot compute until step $t-1$ finishes, which severely bottlenecks GPU utilization. Transformers eliminate temporal step loops: Self-Attention and Feed-Forward layers process all $N$ tokens in parallel via matrix multiplications, leveraging massively parallel GPU cores. The trade-off is memory: standard self-attention has $\mathcal{O}(N^2)$ space/time complexity with sequence length, whereas RNNs have $\mathcal{O}(N)$ compute and constant $\mathcal{O}(1)$ per-step hidden memory.

- **Foundation for [[BERT]]**: BERT takes the Transformer Encoder block (bidirectional self-attention without causal masking) and trains it on Masked Language Modeling (MLM) and Next Sentence Prediction (NSP) to learn deep contextual representations across all words simultaneously.
