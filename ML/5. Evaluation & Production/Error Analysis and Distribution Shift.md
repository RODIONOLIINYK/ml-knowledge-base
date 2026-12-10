# Error Analysis and Distribution Shift
Part of [[Mindmap]]

When a model fails to meet target performance, instead of blindly guessing what architecture to change, we manually inspect errors to find where the model struggles, categorize the errors, and decide priorities.

---

### 1. Manual Error Analysis Table

We take a sample of misclassified instances (e.g. 100 validation or test samples that the model got wrong), examine them one by one, and group them into error categories.

We record:
- **Error % on Train-Val**: Percentage of total errors caused by this category on data from the training distribution.
- **Error % on Test-Val**: Percentage of total errors on data from the real-world/deployment distribution.
- **Potential solutions**: Concrete steps to fix this specific category.
- **Priority**: Decided by error impact and feasibility of the fix.

#### Example Error Analysis Table:

| Error Type | Error % (train-val) | Error % (test-val) | Potential Solutions | Priority |
| :--- | :--- | :--- | :--- | :--- |
| **1. Hard-to-see pedestrians** | 0.1% | 0.1% | • Better sensors | **Low** |
| **2. Reflections** | 0.3% | 0.3% | • Collect more data with reflections<br>• Add synthetic reflections to train set<br>• Try to remove with pre-processing<br>• Better sensors | **Medium** |
| **3. Nighttime scenes** | 0.1% | 1.0% | • Collect more data at night<br>• Synthetically darken training images<br>• Simulate night-time data<br>• Use domain adaptation | **High** |

#### Why Nighttime scenes is High Priority:
- On `train-val` it accounts for only 0.1%, but on `test-val` it accounts for 1.0% (a 10x error increase!).
- This massive gap reveals a severe **Distribution Shift (Data Mismatch)**: the training dataset consisted mostly of daytime scenes, but test/production data contains nighttime scenes.
- Hard-to-see pedestrians is Low Priority because it only accounts for 0.1% of errors, and the solution ("better sensors") requires expensive hardware changes with little net gain.

---

### 2. Diagnosing Distribution Shift vs. Variance

To pinpoint whether an issue is caused by overfitting or by a data mismatch, we create a **Train-Val set** (data with the same distribution as the training set, but not used for training):

1. **Train error vs. Train-Val error gap** $\longrightarrow$ **Variance (Overfitting)**:
   - If the model gets 1% error on Train but 10% error on Train-Val, it simply memorized the training samples. Fix with regularizers, dropout, or more data from the same distribution.
2. **Train-Val error vs. Test-Val error gap** $\longrightarrow$ **Distribution Shift (Data Mismatch)**:
   - If the model gets 2% error on Train-Val, but 12% error on Test-Val, the model generalizes well to its training distribution, but the test data comes from a different distribution (e.g. daytime vs night, or lab audio vs phone audio).

---

### 3. Domain Adaptation

**Domain Adaptation** is a set of techniques used when our training data (**Source Domain**) has a different distribution from our real-world deployment data (**Target Domain**), but we cannot label thousands of new target samples.

#### When to implement it:
- When manual error analysis shows a large gap between Train-Val and Test-Val on specific conditions (e.g. daytime vs nighttime, synthetic simulator vs real world).

#### Types of Domain Adaptation:

1. **Data-Level (Synthetic Generation / Augmentation)**:
   - Modify source domain data to look like target domain data.
   - Examples: synthetically darkening daytime photos, simulating motion blur or lens glare, or adding simulated background noise to clean speech.
2. **Transfer Learning / Fine-Tuning**:
   - Pre-train a large model on the abundant source domain data, then freeze early feature layers and fine-tune only the final layers on a small set of labeled target domain data.
3. **Feature-Level (Domain-Adversarial Neural Networks - DANN)**:
   - The network is trained with two heads: a task predictor and a domain discriminator.
   - The feature extractor is trained to fool the domain discriminator so that the learned internal representations are domain-invariant (the model extracts features that represent the object regardless of whether it is day or night).

---

### 4. Reviewing Dataset & Embedding Representations

Instead of only looking at overall accuracy numbers, it is very useful to **review the dataset visually by building representations (embeddings)**:
- Extract the high-dimensional feature vectors (embeddings) from your neural network for every validation sample.
- Project these embeddings into 2D space using dimensionality reduction techniques (like PCA, t-SNE, or UMAP).
- Color-code points by whether the model's prediction was correct or wrong:
  - This immediately reveals **visual clusters of errors**.
  - Looking at samples inside an error cluster shows you the exact pattern the model struggles with (e.g. all points in that cluster share a specific distortion, low resolution, or missing attribute).

