# System of recommendation optimised using neural networks (S.R.O.N.N)

This is a personal project, with primary goal of building a recommendation system designed to provide suggestions for online platforms—such as e-commerce sites or social media—based on a mathematical foundation that leverages users' past selection habits.

The system is built from scratch, with a focus on optimising computational performance.

## Requirements
`Python 3.10+` and `pip` is fundamental. 

## Installation
``` bash
git clone https://github.com/vennfungus/sronn.git
cd sronn

# Create virtual environment (Recommend)
python -m venv venv

# Activate
source venv/bin/activate      # Linux/macOS
venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

## Project structure

```
sronn/
├── __init__.py
├── config.py                    # Hyperparameters
├── recommender.py               # Main class
├── cli.py                       # CLI: train / eval / recommend
├── README.md
├── .gitignore
│
├── data/
│   ├── __init__.py
│   ├── loader.py                # CSV/JSONL loader + train/val split
│   ├── preprocessor.py          # TweetPreprocessor, ProductPreprocessor
│   ├── csr.py                   # Scratch CSR matrix
│   └── sampler.py               # NegativeSampler
│
├── model/
│   ├── __init__.py
│   ├── embedding.py             # EmbeddingTable
│   ├── two_tower.py             # TwoTower + backward
│   └── loss.py                  # weighted_bce_with_logits
│
├── train/
│   ├── __init__.py
│   ├── trainer.py               # Train loop
│   ├── optimizer.py             # SGD, SparseAdam
│   └── metrics.py               # Recall@K, NDCG@K
│
├── index/
│   ├── __init__.py
│   └── lsh.py                   # LSHIndex
│
├── benchmarks/
│   ├── bench_memory.py
│   ├── bench_speed.py
└── └── bench_recall.py
```

