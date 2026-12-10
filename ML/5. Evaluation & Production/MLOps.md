# MLOps
Part of [[Mindmap]]

As mentioned in [[Evaluation]], in real-world applications where data patterns constantly change (like videocard or clothing markets), models become deprecated as prices change and new trends appear. We are in a **constant retraining loop**. 

**MLOps (Machine Learning Operations)** is the set of tools and practices that automates deployment, monitoring, data pipelines, and this continuous retraining loop.

---

### 1. Pipeline Orchestration: Airflow & Dagster

In production, models need fresh data fetched from multiple sources (cloud buckets, SQL databases, APIs) and reliable scheduled retraining:

- **Apache Airflow**:
  - The industry-standard task orchestrator.
  - Organizes steps as DAGs (Directed Acyclic Graphs) of tasks (e.g. Extract $\to$ Preprocess $\to$ Train $\to$ Evaluate $\to$ Deploy).
  - Handles scheduled reruns, automated retries on failure, and pulls data across various cloud systems.
- **Dagster**:
  - A modern MLOps orchestrator focused on **data assets**.
  - Instead of just asking "did task A run before task B?", it tracks the actual data tables and model artifacts that are produced and their lineage.
  - Very clean for machine learning pipelines because it tracks dependencies between datasets and models directly, making local testing and debugging much simpler.

---

### 2. Feature Store (e.g. Feast, Hopsworks)

A Feature Store is a centralized service that manages feature computation, storage, and serving for both **training** and **real-time inference**:

1. **Avoids Duplicate Code (Training-Serving Skew)**:
   - Without a feature store, data scientists write feature extraction logic in Python for training, and backend engineers have to rewrite the exact same logic in Java/C++ for production inference. This often creates subtle differences (skew) that ruin performance.
   - With a feature store, feature transformations are defined **once** and shared across both offline training (batch files) and online production serving (low-latency key-value stores like Redis).
2. **Preventing Data Leakage via Point-in-Time Correctness**:
   - When calculating historical features (such as *"median number of days between purchases for a user"*), we must NOT compute the median across the whole dataset for a sample that occurred 6 months ago!
   - A feature store performs **time-travel queries**: it guarantees that for any training row at timestamp $T$, the feature is computed strictly using data recorded **before $T$**, preventing future data from leaking into the past.

---

### Related Notes
- [[Evaluation]]
- [[Error Analysis and Distribution Shift]]
- [[Data Augmentation#4. Synthetic Data & Feature-Space Resampling|Synthetic Data]]
