# LSTM (Long Short-Term Memory)
Part of [[Deep Learning]], gated evolution of [[RNNs]]

---

### Core Mechanics

- **Recurrent Bottleneck & The Constant Error Carousel**: Standard [[RNNs]] suffer from catastrophic vanishing gradients because error signals backpropagate through continuous matrix multiplications ($W^T$) and saturating activation functions ($\tanh' \le 1$). Over 30–50 time steps, the gradient vanishes ($0.5^{50} \approx 0$), making long-range dependencies impossible to learn. LSTM resolves this by splitting memory into **two distinct states** and introducing **three multiplicative gates** (each computed from both the **current input word $x_t$** and **previous short-term memory $h_{t-1}$**):
  - **Long-Term Memory — Cell State ($c_t$):** Acts as an additive "conveyor belt" or **library** (**Constant Error Carousel**) that persists across many steps. At each step, gates decide what old information to discard and what new information from $x_t$ to write into it, and the output gate extracts relevant information from it.
  - **Short-Term Memory — Hidden State ($h_t$):** Acts as the **working memory** (the main step-by-step output passed to the next time step and output layer), freshly extracted from the long-term cell state $c_t$ at each step.
  - **Forget Gate ($f_t$):** Controls what proportion of past long-term memory ($c_{t-1}$) to discard given $[h_{t-1}, x_t]$.
  - **Input (Update) Gate ($i_t$):** Controls what new candidate information contributed by $x_t$ to write into long-term memory.
  - **Output Gate ($o_t$):** *(Unique to LSTM vs. [[GRU]])* Controls what fraction of long-term memory ($c_t$) to extract into the short-term hidden state ($h_t$).

- **Gate Mechanics & Step-by-Step Computation**:
  At each time step $t$, the cell receives the current input vector $x_t$ and the previous hidden state $h_{t-1}$:
  - **Step 1 — Forget Gate ($f_t$):** Looks at $h_{t-1}$ and $x_t$, applies a linear transformation with weight matrix $W_f$, and squashes the result through the sigmoid [[Activation Functions]] ($\sigma$):
    $$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$$
    - Output values range strictly between **$0$** (completely purge this memory) and **$1$** (completely keep this memory).
  - **Step 2 — Input Gate ($i_t$) & Candidate Cell State ($\tilde{c}_t$):** Determines what new information to add to the cell state:
    - **Input Gate:** Generates an update filter between $0$ and $1$ via sigmoid:
      $$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$$
    - **Candidate Cell State:** Creates a vector of new candidate values scaled between $-1$ and $+1$ using $\tanh$:
      $$\tilde{c}_t = \tanh(W_c \cdot [h_{t-1}, x_t] + b_c)$$
  - **Step 3 — Updating Cell State ($c_t$):** Combines past memory and new candidate memory via **element-wise addition**:
    $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$
    - Notice that this update is **purely additive**! If $f_t = 1$ and $i_t = 0$, the cell state $c_t$ preserves $c_{t-1}$ indefinitely without decaying.
  - **Step 4 — Output Gate ($o_t$) & Final Hidden State ($h_t$):** Decides what information to emit as the step's output and pass forward to the next layer:
    - The output gate computes an activation filter:
      $$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$$
    - The cell state $c_t$ is squashed through $\tanh$ to bring values into $[-1, 1]$, and multiplied element-wise by the output gate:
      $$h_t = o_t \odot \tanh(c_t)$$

- **Mathematical Solution to Vanishing Gradients**:
  In BPTT, when calculating the gradient of loss with respect to an earlier cell state $c_1$:
  $$\frac{\partial c_t}{\partial c_{t-1}} = f_t + \dots$$
  Because the connection from $c_{t-1}$ to $c_t$ is linear and additive (scaled by $f_t$) rather than a matrix product with a saturating activation derivative, the error signal can flow back 100+ steps with minimal attenuation as long as the network learns to keep $f_t \approx 1$.

- **Comparison: LSTM vs [[GRU]] vs Standard [[RNNs]]**:
  - **Standard [[RNNs]]:** 0 gates, 1 state ($h_t$). Lightest and fastest ($h^2 + hd + h$ parameters, $1\times$), best for **short sequences** ($\approx 10\text{--}20$ steps) before vanishing gradients degrade context.
  - **[[GRU]]:** 2 gates (Reset $r_t$, Update $z_t$), 1 unified memory state ($h_t$), $3(h^2 + hd + h)$ parameters ($3\times$ RNN). No output gate; best for **medium-to-long sequences** with faster convergence and $\approx 25\%$ fewer parameters than LSTM.
  - **LSTM:** 3 gates ($f_t, i_t, o_t$), 2 states (long-term $c_t$ + short-term $h_t$), $4(h^2 + hd + h)$ parameters ($4\times$ RNN). Best for the **longest and most complex sequences** where maintaining a separate long-term memory library is beneficial. All three recurrent architectures share weights across time steps, keeping total parameter counts **low** (independent of sequence length $T$).
