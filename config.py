# src.config 
from dataclasses import dataclass

@dataclass
class Config:
    # Input dimensions (từ model của bạn)
    user_dim: int = 128          # D_u
    item_dim: int = 128          # D_i
    # Embedding
    emb_dim: int = 64            
    use_projector: bool = True   # False if D_u == D_i == emb_dim
    # Training
    lr: float = 0.01
    batch_size: int = 256
    neg_samples: int = 5
    epochs: int = 10
    optimizer: str = "sgd"
    # ANN
    lsh_num_tables: int = 16
    lsh_num_hashes: int = 8
    # Paths
    model_path: str = "checkpoints/model.npz"
    dtype: str = "float32"