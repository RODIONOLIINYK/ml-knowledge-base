# CNN Models Evaluation
Part of [[Evaluation]] and [[CNNs]]

Evaluating Convolutional Neural Networks requires both aggregate metric analysis and spatial interpretability tools to identify misclassifications and spurious visual correlations.

---

### Evaluation Workflow

1. **Confusion Matrix Analysis**:
   - Inspect off-diagonal cells to pinpoint specific class pairs that the model frequently confuses.
   - Highlights failure modes (e.g., visually similar classes or class imbalance) that standard top-1 accuracy obscures.

2. **Visual Saliency & Heatmaps (Grad-CAM)**:
   - Uses the gradient of the predicted class score with respect to the final convolutional feature maps:
     $$L_{\text{Grad-CAM}}^c = \operatorname{ReLU}\left(\sum_k \alpha_k^c A^k\right), \quad \text{where } \alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{ij}^k}$$
   - Produces a coarse 2D heatmap highlighting the exact image regions that positively influenced the prediction, exposing whether the network is relying on true object features or background artifacts (e.g. grass instead of a dog).

3. **Targeted Data Interventions**:
   - When heatmaps reveal spurious correlations or identical features across distinct classes (e.g. catamarans vs. trimarans):
     - Add paired images from identical angles to force the model to focus on discriminating geometric details (such as hull count).
     - Apply targeted data augmentation (cropping, masking background regions, color jitter) to break spurious dependencies.

