# Friend Recommendation in a Social Network Using Deep Neural Networks

A link prediction pipeline on the Stanford SNAP Facebook ego-network dataset, implemented with both **scikit-learn MLP** and **PyTorch MLP**.

## Overview

This project frames friend recommendation as a **binary link prediction** task:

- **Label 1** – edges that existed but were removed (positive samples / true friendships)
- **Label 0** – "hard negative" node pairs that share a 2-hop path but have no edge

Five structural graph features are computed and fed into two MLP classifiers, which are then evaluated on held-out test data.

---

## Results

| Model | Accuracy | ROC-AUC | F1-Score |
|-------------|----------|---------|----------|
| sklearn MLP | 0.7352 | 0.8505 | 0.7747 |
| PyTorch MLP | 0.7532 | 0.8501 | 0.7805 |

Both models show no overfitting (Train/Val AUC gap < 0.05).

---

## Dataset

**Stanford SNAP Facebook** ego-networks  
→ [https://snap.stanford.edu/data/ego-Facebook.html](https://snap.stanford.edu/data/ego-Facebook.html)

- 10 ego-networks merged into one graph
- Largest connected component: **1,034 nodes**, **26,749 edges**
- Node IDs are prefixed per ego-network to avoid collisions

---

## Pipeline

```
Raw Graph (G_full)
      │
      ▼
Temporal Split (20% edges removed → positives)
      │
      ├──► G_past  (training graph)
      │
      ▼
Hard Negative Sampling (2-hop pairs, no edge in G_full)
      │
      ▼
Feature Engineering (on G_past only – no data leakage)
      │
      ▼
Train / Val / Test Split  (70 / 10 / 20 %, stratified)
      │
      ▼
  ┌─────────────────────┐
  │  sklearn MLP        │  (128-64-32, ReLU, L2, early stopping)
  └─────────────────────┘
  ┌─────────────────────┐
  │  PyTorch MLP        │  (64-32, BatchNorm, Dropout, Adam,
  └─────────────────────┘   ReduceLROnPlateau, early stopping)
      │
      ▼
Threshold Tuning (on Val set, maximising F1)
      │
      ▼
Final Evaluation on Test Set (Accuracy, AUC, F1, Confusion Matrix)
```

---

## Features

| Feature | Description |
|---|---|
| `common_neighbors` | \|N(u) ∩ N(v)\| |
| `jaccard` | \|N(u) ∩ N(v)\| / \|N(u) ∪ N(v)\| |
| `adamic_adar` | Σ 1 / log(deg(w)) for w in common neighbors |
| `resource_allocation` | Σ 1 / deg(w) for w in common neighbors |
| `preferential_attachment` | deg(u) × deg(v) |

> Node IDs are **never** used as features to ensure generalisation.

---

## Project Structure

```
friend-recommendation-gnn/
├── notebooks/
│   └── friend_recommendation.ipynb   # Full pipeline notebook
├── src/
│   ├── graph.py          # Graph construction & sampling
│   ├── features.py       # Feature engineering
│   ├── models.py         # sklearn MLP & PyTorch MLP
│   └── evaluate.py       # Metrics, threshold tuning, plots
├── data/
│   └── .gitkeep          # Raw data is downloaded at runtime
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/<YOUR_USERNAME>/friend-recommendation-gnn.git
cd friend-recommendation-gnn

# 2. Create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the notebook
jupyter notebook notebooks/friend_recommendation.ipynb
```

> The dataset is downloaded automatically at runtime from the Stanford SNAP servers — no manual download needed.

---

## Requirements

- Python 3.8+
- See `requirements.txt` for full list

---

## Authors

Group 1 — Alnajm, Coskunsu, Nguyen

---

## License

This project is for academic purposes.
