# CNNs (Convolutional Neural Networks)
Part of [[Deep Learning]]

---

### Core Principles & Architecture

- **Convolution Operations & Kernels**: Learnable small weight matrices (filters) slid across input channels via 2D spatial dot products to produce output feature maps. Early layers extract low-level patterns (edges, corners); deeper layers compose them into semantic structures (textures, objects).

- **Spatial Invariance & Locality**:
  - **Locality**: Assumes spatial correlation is strongest among nearby pixels; each neuron only connects to a local receptive field.
  - **Translation Equivariance / Weight Sharing**: The same kernel weights are reused across every spatial coordinate. A pattern learned in one quadrant is recognized everywhere, reducing parameter counts by orders of magnitude compared to MLPs.

- **Pooling Layers**: Fixed or parameterized downsampling operations (e.g., Max Pooling, Average Pooling) that compress spatial dimensions $(H \times W)$, reducing computation and memory while conferring small-scale translation invariance.

- **Evaluation & Diagnostics**: [[CNN Models Evaluation]] (Grad-CAM heatmaps, confusion matrix analysis).
