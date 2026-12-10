# GRU (Gated Recurrent Unit)
Part of [[Deep Learning]], gated variant of [[RNNs]]

---

### Core Mechanics

- **Architecture Overview & Motivation**: Proposed as a simpler, faster alternative to [[LSTM]] (Cho et al., 2014). Like the LSTM, it solves the vanishing gradient problem in standard [[RNNs]] by using gates (computed from both the **current input word $x_t$** and **previous state $h_{t-1}$**) to decide what information to keep and what to discard. However, instead of splitting short-term and long-term memory, GRU merges them into a **single unified memory state ($h_t$)**—which acts as its long-term memory edited directly in place—and uses only **two gates** (no output gate):
  - **Reset Gate ($r_t$):** Acts like a forget/reset filter, determining how much of the past memory ($h_{t-1}$) to drop when forming the new candidate state from $x_t$.
  - **Update Gate ($z_t$):** Combines the roles of [[LSTM]]'s forget and input gates, determining how much of the old memory ($h_{t-1}$) to retain vs. how much of the new candidate ($\tilde{h}_t$) to write.

- **Gate Computations & Hidden State Update**:
  - **Reset Gate ($r_t$):**
    $$r_t = \sigma(W_r \cdot [h_{t-1}, x_t] + b_r)$$
    - If $r_t \approx 0$, the model forgets the previous hidden state and acts like it's reading the first token of a new sequence.
  - **Candidate Hidden State ($\tilde{h}_t$):**
    $$\tilde{h}_t = \tanh(W_h \cdot [r_t \odot h_{t-1}, x_t] + b_h)$$
    - Notice $r_t \odot h_{t-1}$: the reset gate selectively dampens past hidden features before combining them with input $x_t$.
  - **Update Gate ($z_t$):**
    $$z_t = \sigma(W_z \cdot [h_{t-1}, x_t] + b_z)$$
  - **Final Hidden State ($h_t$):**
    $$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$
    - Acts as an **interpolation**: if $z_t = 0$, $h_t = h_{t-1}$ (completely retains past state, letting gradients flow directly backwards without decay); if $z_t = 1$, $h_t = \tilde{h}_t$ (completely overwrites state with new information).

- **Comparison with [[LSTM]] and standard [[RNNs]]**:
  - **Standard [[RNNs]]:** 0 gates, 1 state ($h_t$), $h^2 + hd + h$ parameters ($1\times$). Lightest, suited for **short sequences**; suffers from vanishing gradients ($0.5^{50} \approx 0$).
  - **GRU:** 2 gates (reset $r_t$, update $z_t$), 1 unified memory state ($h_t$), $3(h^2 + hd + h)$ parameters ($3\times$ RNN). Suited for **medium-to-long sequences**; faster training, lower memory/VRAM consumption, and less prone to overfitting on smaller datasets.
  - **[[LSTM]]:** 3 gates (forget $f_t$, input $i_t$, output $o_t$), 2 states (long-term $c_t$ + short-term $h_t$), $4(h^2 + hd + h)$ parameters ($4\times$ RNN). Suited for the **longest and most complex sequences** where an isolated long-term memory library ($c_t$) is needed. All three share weights across time steps, keeping parameter counts **low** (independent of sequence length $T$).

