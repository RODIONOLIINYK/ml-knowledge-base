# Overfitting & Generalization
Part of [[Mindmap]]

- **Overfitting (High Variance / Low Bias)**: Occurs when a model fits the random noise and idiosyncratic patterns of the training set rather than the true underlying distribution, resulting in low training error but poor test generalization.
- **Generalization**: The ability of a model to perform accurately on novel, unseen data sampled from the same data distribution.

![[Pasted image 20261013100337.png]]

- **Core Regularization Mechanisms**:
  - **Dropout**: Randomly zeroes activations with probability $p$ during training, preventing neuron co-adaptation.
  - **Weight Decay / Regularization**: $L_2$ (Ridge) penalizes large weights; $L_1$ (Lasso) induces sparsity.
  - **Data Augmentation**: Artificially expands diversity to enforce invariant representations.
  - **Cross-Validation**: Evaluates generalization stability across rotated data folds.

![[Pasted image 20261013095404.png|582]]

---

### Underfitting vs Overfitting (Bias-Variance Actions)

We decide how to adjust model complexity and training based on the bias-variance decomposition:

| Problem          | Symptoms                                                                | Root Cause                                                                                  | How to Fix It                                                                                                                                                                                                                              |
| :--------------- | :---------------------------------------------------------------------- | :------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Underfitting** | High training error (model performs worse than baseline or human error) | **High Bias**: The model is too simple to capture the underlying pattern in the data.       | • **Increase model complexity** (add more layers, more units)<br>• Try a new architecture<br>• Add or derive new features<br>• Remove regularization<br>• Tune hyperparameters (learning rate)<br>• Train longer                           |
| **Overfitting**  | Low training error, but high validation/test error                      | **High Variance**: The model memorizes noise and meaningless patterns in the training data. | • Add more training data<br>• **Data augmentation**<br>• Add regularization (Dropout, L1/L2)<br>• **Batch Normalization & Layer Normalization**<br>• Early stopping<br>• Reduce model size or remove features<br>• Apply [[Ensemble Methods\|ensemble approach]] |

> **Note on Strategy:** Always tackle **underfitting first**, and only when the model can fit the data well do we tackle **overfitting second**. (See complete workflow in [[Training and Debugging Strategy]]).

---

### Additional Techniques to Prevent Overfitting

- **Data Augmentation**:
  - Expands effective dataset diversity without collecting new raw data—covering input-space transformations (crops, flips, color jitter), multi-horizon/auxiliary targets, counterfactual feature/history masking, and synthetic data.
  - *(See full taxonomy, caveats, and cross-domain techniques in [[Data Augmentation]].)*

- **Batch Normalization & Layer Normalization**:
  - While primarily used to stabilize gradients and speed up optimization, they also act as **regularizers to prevent overfitting**.
  - In Batch Norm, each sample is normalized using the mean and variance of its mini-batch. Because the batch statistics fluctuate slightly with every random batch, this injects a small amount of noise into layer activations during training, preventing neurons from becoming co-dependent.
  - Layer Norm normalizes across features of a single sample, providing stabilization for sequences in [[Transformers]].

- **Early Stopping**:
  - Track validation loss at the end of each epoch. As training loss continues decreasing while validation loss begins climbing upwards, halt training and restore the model weights from the best validation checkpoint.

- **Reduce Model Size & Feature Pruning**:
  - A model with fewer parameters cannot memorize noise as easily. If training data is small, reduce the number of layers, decrease the hidden layer width, or remove uninformative features.

---

### Deep Double Descent

In classical machine learning, we believe the classic U-shaped curve: as a model gets more parameters, training error goes down, but test error decreases and then shoots up (classic overfitting).

However, in modern deep learning, we observe **Double Descent**:

1. **Underparameterized Regime**: As model capacity increases, bias drops and test error decreases (standard underfitting to good fit).
2. **Interpolation Threshold**: When the number of parameters roughly equals the number of training samples/dimensions ($P \approx N$), the model is *just barely* able to interpolate all training points. Weights must contort drastically to fit every noisy sample ($\|w\|$ explodes), creating a sharp spike of high test error.
3. **Overparameterized Regime (The Second Descent)**:
   - When we have an order of magnitude more parameters than dimensions/data points ($P \gg N$), there is a very large number of weight combinations that achieve **0 training loss**.
   - Because the model starts with weights initialized near zero, gradient descent naturally converges to the **minimum-norm solution** (it finds combinations with smaller weights faster).
   - As we know, **big weights = overfitting almost always**. Because overparameterized models naturally find smoother solutions with smaller weights, the model generalizes better, and test error **decreases a second time**!

> **Note:** Deep double descent isn't a strict universal rule. Depending on the amount of label noise, dataset distribution, and regularization strength, adding parameters can sometimes improve accuracy and sometimes worsen it.
