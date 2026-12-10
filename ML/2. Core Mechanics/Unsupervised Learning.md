# Unsupervised Learning
Part of [[Mindmap]]

In standard supervised learning, we rely on expensive human-annotated labels. In **unsupervised learning**, we train models on raw, unannotated data.

A modern, powerful approach to unsupervised learning (often called **Self-Supervised Learning**) is to **delete, mask, or corrupt parts of the data and make the model predict the missing parts**. Because the original uncorrupted data already contains the ground truth answers, the data supervises itself without needing human annotators!

---

### Masking Across Different Data Modalities

Any data modality that contains internal structure, correlations, and relationships can be trained with this approach:

- **Text**: Hide random words in a sentence with a `[MASK]` token. The model uses surrounding context words to predict the masked word. (This is how [[BERT]] does Masked Language Modeling).
- **Images**: Mask out large patches of an image (e.g. covering 75% of pixel blocks). The model must reconstruct the missing visual pixels, forcing it to understand object shapes, textures, and spatial context (e.g. Masked Autoencoders - MAE).
- **Speech / Audio**: Mask out continuous chunks of the audio waveform or spectrogram. The model predicts the missing acoustic representations based on surrounding sounds (e.g. Wav2Vec).
- **Tabular Data**: Corrupt or mask specific feature values in a row. The model predicts the missing attributes using correlations between the other columns (e.g. TabNet, VIME).

---

### Why it Works
By forcing the model to reconstruct deleted parts, the model is forced to understand the deep underlying structure, grammar, geometry, and correlations of the domain. Once pretrained this way on massive amounts of free, unlabeled data, the model's feature representations can be fine-tuned on our specific task using only a tiny amount of human-labeled data with high accuracy.
