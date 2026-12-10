# Recommendation Systems

Part of [[Mindmap]] and [[Architectures]]

In modern web platforms (YouTube, Netflix, TikTok, Amazon, Spotify), recommendation systems serve millions or billions of items to hundreds of millions of users in real time. Because running an expressive, heavy deep learning model on millions of items for every user request within a strict latency budget ($\le 50\text{ ms}$) is computationally impossible, industrial systems use a **multi-stage funnel architecture**:

$$\text{Entire Catalog } (10^7 - 10^9) \xrightarrow[\approx 10-20\text{ms}]{\text{1. Retrieval}} \text{Candidates } (10^3) \xrightarrow[\approx 5\text{ms}]{\text{2. Filtering}} \text{Feasible Set} \xrightarrow[\approx 30-60\text{ms}]{\text{3. Scoring / Ranking}} \text{Top-K } (50-200) \xrightarrow[\approx 5-15\text{ms}]{\text{4. Re-ranking}} \text{Final Slate } (10-50)$$

Each stage trades catalog breadth for model expressiveness, increasing computational complexity as the candidate pool shrinks.

---

### Stage 1: Retrieval (Candidate Generation & Precomputed Vectors)

- **Objective & Latency:** Maximize **recall** at ultra-low latency ($10-20\text{ ms}$). The system must quickly reduce a catalog of millions/billions down to $\approx 1,000$ relevant candidates without dropping high-value items.
- **The Precomputed Vectors Paradigm (Two-Tower / Dual-Encoder Networks):**
  - **Two-Tower Architecture:** The model consists of two independent sub-networks:
    1. **Item Tower (Offline):** Encodes item attributes (ID, category tags, text descriptions, visual [[Embeddings and Metric Learning|embeddings]]) into a dense vector $\mathbf{v}_i \in \mathbb{R}^D$.
    2. **User Tower (Online):** Encodes dynamic user features (user ID, age/gender, recent interaction sequence, device, current time, query) into a dense vector $\mathbf{u} \in \mathbb{R}^D$.
  - **Offline Precomputation & Vector Indexing:** Because item attributes change relatively infrequently compared to real-time user activity, item vectors $\mathbf{v}_i$ are **precomputed offline in batch or streaming pipelines** and uploaded into an Approximate Nearest Neighbor (**ANN**) index (such as FAISS, ScaNN, or HNSW).
  - **Online Serving:** When a user issues a request:
    1. Only the **User Tower** is evaluated in real time to generate $\mathbf{u}$.
    2. An ANN vector search computes inner products $\langle \mathbf{u}, \mathbf{v}_i \rangle$ or cosine similarities against the millions of precomputed item vectors in $< 10\text{ ms}$.
- **Multi-Channel Retrieval:** Production systems deploy multiple parallel retrieval paths to ensure diverse candidate sourcing:
  - **Vector Semantic Retrieval:** Two-Tower ANN search.
  - **Graph / Collaborative Filtering Retrieval:** Item-to-item co-occurrence (e.g., users who viewed $X$ also viewed $Y$) and graph random walks.
  - **Real-Time Interest Retrieval:** Fast lookup of items similar to the user's last 3 clicked items.
  - **Popularity / Cold-Start Channel:** High-performing trending items for new users.
- **The Fundamental Trade-off / Bottleneck:** Two-Tower networks decouple user and item features until the final dot product. Consequently, they **cannot model cross-features** (e.g., user price sensitivity $\times$ item price, or target item interaction with a specific historical click). That cross-feature modeling is deferred to the Ranking stage.

---

### Stage 2: Filtering (Rules & Hard Constraints)

Before passing candidates to heavy ML models, a fast rule-based engine purges unsuitable items in $< 5\text{ ms}$:
- **Deduplication & Consumption History:** Eliminates items the user already purchased, watched, or explicitly dismissed.
- **Business & Operational Availability:** Removes out-of-stock inventory, region-locked media, or expired promotions.
- **Trust & Safety Compliance:** Filters out NSFW, abusive, hate-speech, or age-restricted content based on moderation flags.

---

### Stage 3: Scoring & Ranking (The Heavy Ranker)

- **Objective & Latency:** Maximize **precision** (evaluating metrics like AUC, GAUC, and LogLoss/BCE). The ranker accurately predicts target engagement probabilities:
  $$\hat{y} = P(\text{click}), \quad P(\text{conversion}), \quad \mathbb{E}(\text{watch time})$$
  Processes $\approx 500 - 2,000$ candidates within a $30-60\text{ ms}$ budget.
- **Architectures & Feature Interaction Modeling:**
  Unlike retrieval, ranking models combine user features, candidate item features, and contextual features **early**, allowing deep cross-feature transformations:
  - **Factorization & Tabular Deep Learning:**
    - **Wide & Deep:** Combines a linear memorization branch with a feedforward deep network for generalization.
    - **DeepFM:** Integrates Factorization Machines with Deep Neural Networks, replacing manual feature engineering of pairwise feature interactions with automatic order-2 dot products:
      $$\hat{y}_{\text{FM}} = \langle \mathbf{w}, \mathbf{x} \rangle + \sum_{i=1}^d \sum_{j=i+1}^d \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j$$
    - **DLRM (Deep Learning Recommendation Model):** Uses massive embedding tables for categorical inputs, processes dense features via bottom MLP, explicitly computes pairwise dot products between all embeddings, and feeds results through a top MLP.
  - **Multi-Task Learning (MTL / MMoE):**
    - Platforms optimize for multiple competing objectives simultaneously (e.g., Click vs Like vs Share vs Purchase).
    - Uses architectures like **MMoE (Multi-gate Mixture-of-Experts)** or **Shared-Bottom Networks** where multiple expert sub-networks are dynamically gated per objective, preventing negative task transfer.

- **[[Transformers#Cross-Attention (Conditioning & External Context)|Cross-Attention]] in Ranking (Target-to-History Attention):**
  - **The Problem with Pooling:** Traditional models use average or sum pooling over a user's click history $[h_1, h_2, \dots, h_L]$, creating a static user embedding that washes out distinct interests (e.g. a user who loves both mechanical keyboards and cooking utensils).
  - **DIN (Deep Interest Network):** Introduced target-aware local activation. It uses the candidate item as an attention query to weight historical items:
    $$\mathbf{v}_U = \sum_{j=1}^L a(h_j, v_{\text{candidate}}) \cdot h_j$$
  - **Modern Linear Cross-Attention (SIM, ETA, STCA):**
    - Sets candidate item as **Query ($Q$)**, user history sequence as **Keys ($K$)** and **Values ($V$)**.
    - Running full self-attention over history + candidate scales quadratically $\mathcal{O}((L + 1)^2)$, which times out on long histories ($L > 1,000$).
    - Target-to-history cross-attention computes 1 query against $L$ keys, reducing complexity to **strictly linear $\mathcal{O}(L)$**, allowing ranking models to attend directly over life-long user histories ($10,000+$ past actions) in real time.

---

### Stage 4: Re-Ranking (Slate Optimization & Global Polish)

- **Objective & Latency:** Optimize the final recommended **slate** ($10-50$ items) as a cohesive list within $5-15\text{ ms}$.
- **Pointwise vs. Listwise Paradigm:**
  - The Ranking stage is **pointwise**: it scores each candidate item independently in a vacuum. If a user likes smartphones, a pointwise ranker will output 10 slightly different smartphone models as the top 10 results.
  - The Re-ranking stage is **listwise**: it evaluates mutual dependencies, visual competition, and synergy among items placed together on screen.
- **Architectures & Paradigms:**
  - **PRM (Personalized Re-ranking Model):** Takes the top-$K$ candidates from the ranker, embeds both their item features and pointwise rank scores, and passes the entire list through a **Transformer encoder with Self-Attention**. This allows every candidate item to attend to all other candidate items in the proposed slate, modeling **inter-item synergy and competition** (e.g., placing an accessory next to a primary device).
  - **Generative & Small Language Model (SLM) Re-rankers:** Emerging architectures (e.g., RecRanker, Seq2Slate) formulate re-ranking as sequence generation or permutation prediction, directly emitting the optimal sequence of item IDs.
- **Diversity & Novelty Algorithms:**
  - **MMR (Maximal Marginal Relevance):** Greedily selects items by balancing relevance to the user against redundancy with already chosen items in the slate:
    $$\text{MMR} = \operatorname{argmax}_{D_i \in R \setminus S} \left[ \lambda \cdot \text{Score}(D_i) - (1 - \lambda) \cdot \max_{D_j \in S} \text{Sim}(D_i, D_j) \right]$$
  - **DPP (Determinantal Point Processes):** Uses the determinant of a kernel matrix constructed from item quality scores and pairwise similarity to sample diverse, high-performing item subsets in polynomial time.
- **Exploration vs. Exploitation (Bandits):**
  - Pure exploitation leads to feedback loops and filter bubbles (recommending only what the user has clicked before).
  - Uses **Multi-Armed Bandits (MAB)**, $\epsilon$-greedy, or Thompson Sampling to reserve a controlled fraction (e.g., $3-5\%$) of impressions for new, cold-start, or exploratory content to discover emerging user preferences.
- **Business Logic & Presentation Layout:**
  - Enforces layout constraints: ad slot spacing (e.g., exactly 1 sponsored card every 4 organic posts), category caps (e.g., maximum 2 items per category in top 5), and creator exposure balancing.

---

### Practical Feature Engineering: Zero-ML Univariate Feature Screening

Before spending training compute on a new feature (or pruning an existing one), treat **each raw feature column alone** as a parameter-free ranker on a strictly historical **train-only probe window** (features computed strictly `< as_of_date`; never touch validation/test):

1. **Decompose by Cohort (Never Mix Regimes):**
   - **Returning Unseen:** Returning users with $\ge 1$ newly adopted item, candidates masked strictly to unseen items.
   - **First-Observed Cold-Start:** Zero-history users, all eligible candidates.
   - **Hard Repeat:** Previously bought items only, filtered to users with $> K$ past items so Top-$K$ recall is not trivially $100\%$.
2. **Test Both Directions (`hi`/`lo`) with Random Tie-Breaking:**
   - Rank candidates by both $+x_{ij} + \varepsilon_{ij}$ (`hi`) and $-x_{ij} + \varepsilon_{ij}$ (`lo`), adding tiny deterministic jitter $\varepsilon_{ij} \sim U(0, 10^{-7})$ before `argpartition` so ties (e.g., binary flags or clipped values) never leak item-ID sort order.
   - Strong `lo` / $\text{AUC} \ll 0.5$ indicates a valid **inverse relationship** (e.g., recency or item age) — keep it; trees and neural nets use inverse signals automatically.
3. **Require Both Top-$K$ Recall and Tie-Safe Per-Basket AUROC:**
   - Compute per-basket Mann-Whitney $U$ using 1-based ascending **midranks** (average rank for ties), then average across baskets (see [[Evaluation]]):
     $$\text{AUC}_i = \frac{\sum_{j \in \text{Pos}_i} \text{rank}(x_{ij}) - \frac{P(P+1)}{2}}{P \cdot N}$$
   - Outlier-spiking features (e.g., rare-item lift) and clipped/saturated features can score low on Top-$K$ yet have high global AUROC. Only prune features that fail **both** metrics in **both** directions across **all** cohorts.
4. **Caveats:**
   - **Non-monotonic (U / inverted-U) features:** Cadence/age features (e.g., optimal replenishment cycle) can show linear $\text{AUC} \approx 0.50$ despite carrying real signal — verify non-monotonicity before pruning.
   - **User/context-level features:** Features constant across all candidates in a basket cannot rank items; audit them against basket-level targets (e.g., `AUC(has_new_item)`, Pearson `r(basket_size)`).
   - **Incremental lift:** Standalone strength can overlap with existing features; confirm final value with a controlled ablation.

---

### Repeat-vs-Unseen Imbalance & Shortcut Collapse

In replenishment / next-basket recommendation, repeat purchases often dominate targets (e.g., ~85–90% repeat vs. 10–15% new-to-user), causing models to plateau on discovery:
- **Metric Dilution & Repeat Crowding:** Overall NDCG@K is mostly governed by repeat ordering, and higher per-item repeat probabilities fill most Top-$K$ slots—compressing mixed `New@K` even when unseen ranking is strong.
- **Tabular Shortcut Collapse:** When strong tabular features (repeat counts, recency, co-purchase stats) are concatenated into a shared scoring MLP, the MLP absorbs most loss reduction from tabular shortcuts and starves sequence cross-attention of gradients.
- **Why Naive Fixes Fail:** Never downsample repeats in validation/test (breaks production realism); upweighting unseen positives on a single shared head ruins repeat-vs-unseen calibration; dropping repeat features crashes overall NDCG.

#### Solution: Dedicated Unseen Head + Feature-Group Dropout + Affine Calibration
1. **Decoupled Discovery Head (`head_unseen`):**
   - Keep `head_main` trained on all eligible candidates for repeat precision and calibrated overall scores.
   - Add an inference-capable `head_unseen` trained **exclusively on unseen candidates** (masking out previously bought items from its loss), taking non-repeat tabular features + neural representations. 100% of its gradients optimize unseen-vs-unseen discrimination.
2. **Structured Feature-Group Dropout (Train-Only, e.g., 70/30):**
   - On ~70% of batches, `head_unseen` sees all non-repeat features (full user/item context + neural).
   - On ~30% of batches, mask out user-specific tabular shortcuts, leaving only cold-start global item stats + neural representations—forcing sequence attention and embeddings to learn genuine cross-sell signal (see [[Data Augmentation#3. Counterfactual Augmentation (Feature / History Masking)|Counterfactual Feature Masking]]). At inference, keep 100% of features enabled.
3. **2-Parameter Affine Calibration:**
   - Serve `head_unseen` directly for a pure discovery slate (*"New items to explore"*), or merge into a calibrated mixed Top-$K$ slate:
     $$s_{\text{final}}(c, p) = \begin{cases} s_{\text{main}}(c, p) & \text{if } \text{is\_repeat}(c, p) = 1 \\ a \cdot s_{\text{unseen}}(c, p) + b & \text{if } \text{is\_repeat}(c, p) = 0 \end{cases}$$
   - Fit $(a, b)$ on a held-out late-train calibration slice (or 2-fold OOF CV) so calibration cannot overfit; $b$ also acts as an explicit discovery-boost knob.
4. **Dual Evaluation:** Always report both **Mixed Top-$K$** (`Recall@K`, `NDCG@K`, `New@K`) and **Pure Unseen@K / Unseen NDCG@K** (repeats masked out) on the untouched validation split.
