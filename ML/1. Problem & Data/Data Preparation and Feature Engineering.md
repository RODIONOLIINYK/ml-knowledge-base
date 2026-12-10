# Data Preparation and Feature Engineering
Part of [[Mindmap]]

Core data preprocessing, cleaning, outlier handling, pipeline debugging, and feature engineering principles before training a model (see [[Problem Formulation and Goal Discovery]] for framing the task first).

---

### Data Processing

Before analyzing and processing data for training:

- **Feature space** - Multidimensional coordinate space where each axis corresponds to an input feature.
- **Feature vector** - Ordered numerical vector $\mathbf{x} = [x_1, x_2, \dots, x_D]$ characterizing a single sample.
- **Separating hyperplane** - Linear decision boundary ($\mathbf{w}^T\mathbf{x} + b = 0$) dividing feature space into class regions.
- **Decision regions** - Sub-spaces partitioned by the decision boundary mapping inputs to specific class outputs.

#### Key Preprocessing Rules:
1. **Data Normalization / Standardization**: Scale features (e.g. Z-score, Min-Max) so gradient updates remain balanced across dimensions. (Not required for tree-based models).
2. **Pipeline Verification**: Validate loading, transforms, and pipeline execution on a tiny subset before scaling up.

---

### Data Preparation Challenges

| Problem | Why It Matters | Typical Solution |
| :--- | :--- | :--- |
| **Missing values** | Incomplete signal | Imputation (median, mode, k-NN) or missingness indicator flags |
| **Duplicate records** | Distorts class frequencies and causes data leakage across splits | Deduplication |
| **Outliers** | Skews gradients and pulls model parameters toward noise | Investigate, correct, cap (Winsorize), or use robust losses (MAE/Huber) |
| **Incorrect labels** | Injects false training signal and bounds accuracy | [[Labeling#Finding Mislabeling in Datasets & High-Loss Inspection\|High-loss error inspection]] |
| **Inconsistent formats** | Broken parsing and non-comparable values | Schema enforcement, date standardization, unit conversion |
| **Imbalanced classes** | Accuracy paradox (model ignores minority class) | Class weighting, [[Loss Functions#Focal Loss\|Focal Loss]], SMOTE, [[Imbalanced Datasets]] |
| **Biased sampling** | Training distribution diverges from production | Stratified sampling, [[Error Analysis and Distribution Shift#3. Domain Adaptation\|Domain adaptation]] |
| **Data leakage** | Optimistic validation scores that collapse in production | Fit scalers/encoders strictly on training splits; remove predictive future features |
| **Noisy features** | Increases variance and slows convergence | Feature selection, L1 regularization, dimensionality reduction |

#### Handling Outliers: Investigate, Correct, Cap, or Use Robust Methods

Outliers are data points that lie abnormally far away from other observations. Handling them effectively requires a 4-step framework:

1. **Investigate (Never Delete Blindly!)**:
   - First, detect outliers using statistical rules:
     - **Z-score**: Points where $|z| > 3$ (more than 3 standard deviations from the mean).
     - **IQR Rule**: Points below $Q_1 - 1.5 \times \text{IQR}$ or above $Q_3 + 1.5 \times \text{IQR}$ (visualized via box plots).
   - Then, investigate the root cause:
     - Is it a **measurement or logging error** (e.g. human age = 250, sensor glitch sending negative voltage)?
     - Or is it a **genuine, valid extreme event** (e.g. Black Friday traffic spike, a billionaire's bank balance, or a rare medical anomaly)? Genuine extreme events contain valuable real-world signal and deleting them causes the model to fail when encountering them in production!

2. **Correct**:
   - If an outlier is caused by an identifiable data collection bug or unit mismatch (e.g. someone entered weight in grams instead of kilograms, or temperatures recorded in Fahrenheit instead of Celsius), correct the value directly in the data cleaning pipeline rather than discarding the entire sample.

3. **Cap (Winsorization / Clipping)**:
   - When outliers are genuine but so extreme that they would destabilize gradient descent, we **cap** them.
   - We define upper and lower thresholds (such as the 1st and 99th percentiles, or $Q_3 + 1.5 \times \text{IQR}$). Any values above the upper threshold are clamped to that boundary.
   - *Advantage:* Keeps the sample in the dataset and preserves its relative ordering, while preventing extreme values from dominating weight updates.

4. **Use Robust Methods**:
   - When data naturally contains heavy tails or noise, switch to techniques that are inherently immune to outliers:
     - **Robust Loss Functions**: Use **MAE** (L1 loss) or **Huber Loss** instead of MSE (see [[Loss Functions]]). MSE squares the error, giving an outlier $100\times$ more leverage over gradient updates than normal points!
     - **Robust Scaling**: Use `RobustScaler` (which scales using median and IQR) instead of standard Z-score normalization (because mean and standard deviation are themselves heavily corrupted by outliers).
     - **Robust Models**: Tree-based algorithms (Decision Trees, Random Forests, XGBoost) split data based on rank thresholds rather than distance, making them naturally resistant to extreme values in feature space.

---

### Common Issues in Dataset Processing & Pipelines

Most model failures are caused by bugs in the data pipeline rather than the model code:
- **Shape mismatches**: Tensor dimensions not matching expected inputs between layers. Common in computer vision when mixing channel formats (`(B, C, H, W)` in PyTorch vs `(B, H, W, C)` in TensorFlow) or forgetting to add a batch dimension during inference (passing `(3, 224, 224)` instead of `(1, 3, 224, 224)`).
- **Casting issues**: Passing integer labels as float32, or using mixed precision without proper casting, or having string/object types silently present in numerical dataframe columns.
- **Label misalignments**: Shuffling the input features and target labels separately so inputs map to the wrong targets, or labels indexed 1 to $K$ instead of 0 to $K-1$ for cross-entropy loss.

---

### Feature Extraction vs. Feature Engineering

- **Feature Extraction**: Automatically or algorithmically transforming raw unstructured inputs into numerical representations. For example, using convolutional filters in [[CNNs]] or pretrained [[Transformers]]/[[BERT]] embeddings to extract dense vectors from text or images.
- **Feature Engineering**: Manually constructing new, meaningful attributes or multi-view clues using domain knowledge so the model does not have to infer hard geometric/domain relationships from scratch.
  - *Tabular example:* Extracting day-of-the-week from a timestamp or calculating debt-to-income ratio from banking records.
  - *Computer Vision / Multi-View Clue example:* If the task requires verifying that an object is the **primary subject filling the frame** (not a small detail in the background), evaluating only the full image is ambiguous. Evaluating **both the full image and a center crop** (or comparing object presence/confidence across full vs. cropped views, or computing bounding-box-to-image area ratio) gives an explicit spatial coverage clue: if the object is present in the full image but drops sharply in the center crop, it lies in the background/periphery and is unsuitable.

---

### Related Notes
- [[Problem Formulation and Goal Discovery]]
- [[Labeling]]
- [[Data Augmentation]]
- [[Imbalanced Datasets]]
- [[Error Analysis and Distribution Shift]]
- [[Recommendation Systems#Practical Feature Engineering: Zero-ML Univariate Feature Screening|Zero-ML Univariate Feature Screening]]
