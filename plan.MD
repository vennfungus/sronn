# Kế hoạch xây dựng hệ thống Recommend — Bản đặc tả (không code)

> **Mục tiêu**: Xây dựng class `Recommender` hoàn chỉnh — **hệ thống quyết định (decision/ranking system)** — nhận **feature vectors đã xử lý sẵn** từ model của người dùng, không cần preprocess dữ liệu thô. Scratch hoàn toàn (numpy + stdlib), tối ưu memory & speed, chạy end-to-end trên Windows + Python 3.10 + GCC 6.3.

---

## 1. Môi trường & ràng buộc

### 1.1 Môi trường hiện có

| Thành phần | Phiên bản | Trạng thái | Ghi chú |
|---|---|---|---|
| Python | 3.10 | ✅ | Runtime chính |
| numpy | (cài) | ✅ | BLAS wrapper — **được phép** |
| GCC/G++ | 6.3.0 (MinGW.org) | ✅ | **Cũ** — thiếu C++17, AVX-512 kém |
| Clang | — | ❌ | Có thể cài nếu cần |
| Node/npm | 11.9.0 | ✅ | Không dùng |
| OS | Windows | — | Lưu ý path, DLL, `.exe` |

### 1.2 Ràng buộc

- **Không dùng**: `scikit-learn`, `torch`, `tensorflow`, `faiss`, `hnswlib`, `scipy.sparse`, `scipy.optimize`.
- **Được dùng**: `numpy` (BLAS), `stdlib` (`json`, `csv`, `argparse`, `dataclasses`, `pathlib`, `re`).
- **Dtype**: `float32` xuyên suốt (tiết kiệm 50% memory).
- **Indices**: `int32` (đủ cho 2B non-zero).
- **Không assembly**, không viết BLAS riêng.
- **GPU**: tùy chọn qua CuPy (Phase 3), không bắt buộc.
- **Không preprocess**: hệ thống **không** encode user/item, **không** tokenize, **không** hashing trick, **không** embedding table theo ID. Vector đã có sẵn từ model của người dùng.

### 1.3 Phi mục tiêu

- Không distributed training.
- Không viết CUDA kernel tay (trừ khi Phase 3 yêu cầu).
- Không hỗ trợ real-time online learning (chỉ batch retrain).
- Không xử lý dữ liệu thô (text, categorical, ...) — model của người dùng lo phần đó.

---

## 2. Định nghĩa Input/Output

### 2.1 Input (từ model của người dùng)

- **User vectors**: ánh xạ `user_id → vector đặc trưng` (mảng `float32`, kích thước `D_u`).
- **Item vectors**: ánh xạ `item_id → vector đặc trưng` (mảng `float32`, kích thước `D_i`).
- **Interactions**: danh sách bộ ba `(user_id, item_id, weight)` — weight là cường độ tín hiệu (like/comment/purchase/... do model của người dùng quyết định).

**Điều kiện tiên quyết**:
- Mọi `user_id` trong interactions phải có trong `user_vecs`.
- Mọi `item_id` trong interactions phải có trong `item_vecs`.
- Vector phải cùng dtype `float32` (hệ thống cast nếu cần).
- `D_u` và `D_i` có thể khác nhau; hệ thống xử lý qua Projector.

### 2.2 Output

- `recommend(user_id, k)` → danh sách `k` item IDs có điểm cao nhất.
- `score(user_id, item_id)` → điểm số thực (dot product + bias).
- `evaluate(val_interactions, k)` → Recall@K, NDCG@K.

---

## 3. Kiến trúc tổng thể

```
┌─────────────────────────────────────────────────────────────┐
│                  Recommender (class)                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Input: user_vecs, item_vecs, interactions                  │
│                                                             │
│  ┌────────────────┐    ┌────────────────┐   ┌────────────┐  │
│  │  Projector     │    │   TwoTower     │   │  LSHIndex  │  │
│  │  (optional)    │──▶│  (project +    │──▶│  (ANN)     │  │
│  │  D → emb_dim   │    │   dot product) │   │            │  │
│  └────────────────┘    └────────────────┘   └────────────┘  │
│         │                     │                     │       │
│         ▼                     ▼                     ▼       │
│  ┌────────────────┐   ┌────────────────┐   ┌────────────┐  │
│  │  CSRMatrix     │   │  Global bias   │   │ Save/Load  │  │
│  │  (sparse)      │   │                │   │ (.npz)     │  │
│  └────────────────┘   └────────────────┘   └────────────┘  │
│         │                     │                     │       │
│         ▼                     ▼                     ▼       │
│  ┌────────────────┐   ┌────────────────┐   ┌────────────┐  │
│  │ NegativeSampler│   │   Trainer      │   │ Evaluator  │  │
│  │ (popularity)   │   │ (SGD/Adam)     │   │ (Recall)   │  │
│  └────────────────┘   └────────────────┘   └────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 3.1 Luồng dữ liệu

```
Vector dicts + interactions (từ model của bạn)
   │
   ▼
Loader ──▶ user_vecs, item_vecs, interactions
   │
   ▼
CSRMatrix ──▶ sparse interaction matrix
   │
   ▼
TwoTower.fit() ──▶ Projector (nếu cần) + global bias
   │
   ▼
LSHIndex.build() ──▶ ANN index trên item vectors (đã project)
   │
   ▼
Recommender.recommend(user_id, k) ──▶ top-K item IDs
```

### 3.2 Điểm khác biệt cốt lõi so với hệ thống có preprocess

- **Không có** bước encode user/item.
- **Không có** embedding table theo ID (1M buckets).
- **Thay bằng** `Projector` — ma trận chiếu nhỏ `(D, emb_dim)` học được.
- **Memory embedding**: từ 256 MB → ~32 KB (chỉ ma trận chiếu).
- **Train speed**: nhanh hơn (matmul trực tiếp, không lookup + mean).
- **Cold-start**: do model của người dùng lo (họ cung cấp vector cho item mới).

---

## 4. Cấu trúc thư mục

```
sronn/
├── __init__.py
├── config.py                    # Hyperparameters
├── recommender.py               # Main class
├── cli.py                       # CLI: train / eval / recommend
│
├── data/
│   ├── __init__.py
│   ├── loader.py                # Load vector dicts + interactions
│   ├── csr.py                   # Scratch CSR matrix
│   └── sampler.py               # NegativeSampler
│
├── model/
│   ├── __init__.py
│   ├── projector.py             # Linear projection D → emb_dim
│   ├── two_tower.py             # TwoTower + backward
│   └── loss.py                  # weighted_bce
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
├── tests/
│   ├── test_csr.py
│   ├── test_gradient.py         # Numerical gradient check
│   ├── test_lsh.py
│   └── test_end_to_end.py
│
└── benchmarks/
    ├── bench_memory.py
    ├── bench_speed.py
    └── bench_recall.py
```

---

## 5. Đặc tả từng module

### 5.1 `config.py`

**Mục tiêu**: lưu hyperparameters và cấu hình dimension.

**Nội dung**:
- `user_dim`: kích thước vector user từ model của người dùng.
- `item_dim`: kích thước vector item.
- `emb_dim`: không gian chung sau projection.
- `use_projector`: cờ bật/tắt projection (tắt khi `user_dim == item_dim == emb_dim`).
- `lr`, `batch_size`, `neg_samples`, `epochs`, `optimizer` (`sgd` | `adam`).
- `lsh_num_tables`, `lsh_num_hashes`.
- `model_path`, `dtype`.

**Tối ưu**: `use_projector=False` khi vector đã cùng dimension → bỏ hoàn toàn ma trận chiếu, tiết kiệm memory + compute.

---

### 5.2 `data/loader.py`

**Mục tiêu**: load vector dicts và interactions từ file.

**API**:
- `load_vectors(path)`: đọc file `.npz` chứa `ids` và `vectors` → trả `dict[int, ndarray]` (float32).
- `load_interactions(path)`: đọc JSONL/CSV → trả danh sách `(user_id, item_id, weight)`.
- `train_val_split(interactions, val_ratio, seed)`: chia train/val (random hoặc theo thời gian nếu có timestamp).

**Tối ưu**:
- `np.load` vectorized.
- `json.loads` per line đủ nhanh cho 1M dòng (~10s).
- Cast sang `float32` ngay khi load.

---

### 5.3 `data/csr.py`

**Mục tiêu**: lưu interaction thưa, tiết kiệm 99.999% memory so với dense.

**API**:
- `CSRMatrix.from_coo(rows, cols, values, shape)` → build CSR vectorized.
- `row(i)` → trả view `(indices, values)` của hàng i.
- `nnz()` → số non-zero.
- `to_dense()` → chỉ dùng cho test.

**Tối ưu**:
- `np.argsort(rows, kind='stable')` + `np.add.at` + `np.cumsum` → build vectorized.
- `int32` cho `indices`/`indptr`, `float32` cho `data`.
- Không copy khi `row(i)`.

**Test**: `from_coo` → `to_dense` khớp với dense reference.

---

### 5.4 `data/sampler.py`

**Mục tiêu**: negative sampling với phân phối `popularity^0.75` (word2vec style).

**API**:
- `NegativeSampler(item_popularity)`: khởi tạo CDF.
- `sample(n, rng)`: trả `n` item IDs theo phân phối.

**Tối ưu**: `np.searchsorted` vectorized → 10K samples trong ~1 ms.

---

### 5.5 `model/projector.py`

**Mục tiêu**: chiếu vector từ `D_u`/`D_i` về `emb_dim` chung. Đây là **thành phần thay thế Preprocessor**.

**API**:
- `Projector(in_dim, out_dim)`: khởi tạo ma trận `W` (Xavier init) và bias `b`.
- `forward(x)`: `x @ W + b` — hỗ trợ cả 1D và batch 2D.
- `backward(x, grad_out, lr)`: cập nhật `W`, `b` bằng SGD.

**Tối ưu**:
- Nếu `use_projector=False` → không khởi tạo Projector, dùng vector trực tiếp.
- `x @ W` dùng BLAS → nhanh.
- `W` float32.

**Khi nào cần Projector**:
- `D_u != D_i` → bắt buộc (2 projector: user + item).
- `D_u == D_i != emb_dim` → cần (2 projector).
- `D_u == D_i == emb_dim` → **không cần** (`use_projector=False`).

---

### 5.6 `model/two_tower.py`

**Mục tiêu**: Two-Tower NN với forward + backward hoàn chỉnh. Nhận vector trực tiếp (không lookup embedding).

**API**:
- `user_vector(user_vec)` → project nếu cần, else trả nguyên.
- `item_vector(item_vec)` → tương tự.
- `forward(user_vecs, pos_vecs, neg_vecs)` → trả `pos_logits`, `neg_logits`, `cache`.
- `backward(cache, grad_pos, grad_neg, lr)` → cập nhật Projector (nếu có) + global bias.

**Công thức**:
- `pos_logits = sum(user_vec * pos_vec, axis=1) + global_bias`
- `neg_logits = einsum('bd,bkd->bk', user_vec, neg_vec) + global_bias`

**Tối ưu**:
- **Không có embedding table** khi `use_projector=False` → memory = 0 cho embedding.
- Khi `use_projector=True` → chỉ 2 ma trận `(D, emb_dim)` nhỏ.
- Vector truyền thẳng → **zero-copy** nếu cùng dtype.
- `np.einsum` cho neg_logits → BLAS-friendly.
- `broadcast_to` tránh copy khi backward.

**Kiểm tra gradient**: numerical gradient check trong `tests/test_gradient.py`.

---

### 5.7 `model/loss.py`

**Mục tiêu**: weighted BCE với logits, numerically stable.

**API**:
- `sigmoid(x)`: stable form (không overflow).
- `weighted_bce_with_logits(logits, labels, weights)` → trả `(loss, grad_wrt_logits)`.

**Tối ưu**: vectorized hoàn toàn, stable form `max(x,0) - x*y + log1p(exp(-|x|))`.

---

### 5.8 `train/optimizer.py`

**Mục tiêu**: SGD và SparseAdam (chỉ update bucket đã chạm).

**API**:
- `SGD(lr)`: `step(table, ids, grads)` → cập nhật sparse.
- `SparseAdam(table_shape, lr, beta1, beta2, eps)`: state `m`, `v` full shape (Phase 3: dict), chỉ update bucket đã chạm.

**Tối ưu**: `SparseAdam` tránh update toàn bộ table mỗi bước.

---

### 5.9 `train/trainer.py`

**Mục tiêu**: train loop hoàn chỉnh — shuffle, batch, negative sampling, forward, loss, backward, update.

**API**:
- `train_epoch(csr, user_vecs, item_vecs)` → trả loss trung bình.
- `train(csr, user_vecs, item_vecs, val_csr, epochs)` → train nhiều epoch, in loss + val Recall@K.

**Luồng một batch**:
1. Lấy batch user IDs (shuffle).
2. Từ CSR, lấy positive items + weights cho từng user.
3. Flatten thành danh sách `(user_id, item_id, weight)`.
4. Sample `K` negative item IDs cho mỗi positive.
5. Gather vectors từ dict `user_vecs`, `item_vecs`.
6. Forward → `pos_logits`, `neg_logits`.
7. Loss: weighted BCE cho positive (label=1, weight=p_weights) và negative (label=0, weight=1).
8. Backward → cập nhật Projector + global bias.
9. Ghi loss.

**Tối ưu**:
- Batch negative sampling vectorized.
- `np.concatenate` thay vì loop append.
- Có thể thêm progress bar (optional).

---

### 5.10 `train/metrics.py`

**Mục tiêu**: đánh giá chất lượng ranking.

**API**:
- `recall_at_k(recommended, ground_truth, k)` → tỉ lệ item đúng được recommend.
- `ndcg_at_k(recommended, ground_truth, k)` → chất lượng thứ hạng.
- `evaluate(model, val_csr, user_vecs, item_vecs, k)` → chạy recommend cho từng user trong val, tính metric trung bình.

**Tối ưu**: vectorized nếu có thể; loop qua user là chấp nhận được cho val set nhỏ.

---

### 5.11 `index/lsh.py`

**Mục tiêu**: ANN search bằng Random Hyperplane LSH (scratch).

**API**:
- `LSHIndex(dim, num_tables, num_hashes, seed)`: khởi tạo random planes.
- `add(ids, vecs)`: build buckets.
- `search(query, k)`: trả candidate item IDs.

**Cơ chế**:
- Mỗi table có `num_hashes` hyperplane ngẫu nhiên.
- Hash vector = bit sign của projection, packed thành int.
- Query: hash → lấy bucket → union candidates → giới hạn `k`.

**Tối ưu**:
- Bit packing bằng numpy.
- `set` cho dedup candidate.
- **Giới hạn**: recall ~70–90%. Phase 3 có thể nâng cấp HNSW-mini.

---

### 5.12 `recommender.py`

**Mục tiêu**: class chính, orchestrate toàn bộ pipeline.

**API**:
- `__init__(cfg)`: khởi tạo config, model, index.
- `fit(user_vecs, item_vecs, interactions, val_ratio)`:
  1. Build CSR từ interactions.
  2. Train/val split.
  3. Khởi tạo TwoTower.
  4. Tính popularity → NegativeSampler.
  5. Train bằng Trainer.
  6. Build LSH index trên item vectors (đã project).
- `recommend(user_id, k)`:
  1. Lấy user vector từ `user_vecs`.
  2. Project nếu cần.
  3. LSH search `k*10` candidate.
  4. Re-rank bằng exact dot product.
  5. Trả top-k.
- `score(user_id, item_id)` → dot product + global bias.
- `save(path)` / `load(path)`: lưu/tải model params, config, item_ids, LSH planes.

**Tối ưu**:
- `user_vecs` / `item_vecs` — **không copy**, chỉ giữ reference tới dict của người dùng.
- `item_vecs_proj` chỉ build 1 lần khi fit → lưu vào index.
- `recommend` chỉ project candidate (không project toàn bộ 1M item mỗi request).
- Over-fetch `k*10` + re-rank bằng exact dot product → recall cao + nhanh.
- `savez_compressed` cho disk.

**Lưu ý**: `recommend` cần `user_vecs[user_id]` — người dùng phải truyền `user_vecs` vào `fit` và giữ reference, hoặc truyền riêng vào `recommend(user_id, user_vec, k)`.

---

### 5.13 `cli.py`

**Mục tiêu**: giao diện dòng lệnh cho train / eval / recommend.

**Lệnh**:
- `train --users u.npz --items i.npz --interactions inter.jsonl --model model.npz --epochs 10`
- `eval --model model.npz --users u.npz --items i.npz --val inter_val.jsonl --k 10`
- `recommend --model model.npz --users u.npz --items i.npz --user_id 123 --k 10`

**Tối ưu**: load vector dicts một lần, dùng cho cả train/eval/recommend.

---

## 6. Test suite

### 6.1 `tests/test_csr.py`
- `from_coo` → `to_dense` khớp dense reference.
- `row(i)` trả đúng indices/values.
- `nnz()` đúng.

### 6.2 `tests/test_gradient.py` (quan trọng)
- **Numerical gradient check**: so sánh analytical gradient (từ `backward`) với numerical gradient (finite difference) cho Projector và global bias.
- Sai số < 1e-3 → pass.

### 6.3 `tests/test_lsh.py`
- `add` + `search` trả candidate.
- Recall > 0.7 trên synthetic data (random vectors, query = 1 vector trong tập).

### 6.4 `tests/test_end_to_end.py`
- Tạo synthetic data: 100 user, 500 item, 5000 interaction, vector ngẫu nhiên.
- `fit` → `recommend` → không crash.
- Loss giảm theo epoch.
- Recall@10 > 0.05 (baseline thấp).
- Save → load → recommend cho kết quả giống nhau.
- `use_projector=False` hoạt động khi `D_u == D_i == emb_dim`.

---

## 7. Benchmark

### 7.1 `benchmarks/bench_memory.py`
- Đo peak memory (`tracemalloc`) và RSS (`psutil`) khi fit.
- So sánh `use_projector=True` vs `False`.
- Ước tính memory cho 1M item.

### 7.2 `benchmarks/bench_speed.py`
- Training time per epoch.
- Inference latency (p50, p99) cho 1000 request.
- LSH search time vs brute force.

### 7.3 `benchmarks/bench_recall.py`
- Recall@K vs K (K = 1, 5, 10, 50, 100).
- So sánh LSH vs brute force (exact).

---

## 8. Lộ trình triển khai

### Phase 1: Chạy end-to-end (bắt buộc)

| Task | Ước tính | Output |
|---|---|---|
| P1.1: `csr.py` + test | 1h | CSR hoạt động |
| P1.2: `projector.py` + test | 1h | Projection + backward |
| P1.3: `two_tower.py` forward + backward + gradient check | 2.5h | Model train được |
| P1.4: `loss.py` + test | 0.5h | BCE stable |
| P1.5: `sampler.py` + test | 0.5h | Negative sampling |
| P1.6: `trainer.py` train loop | 2h | Train chạy |
| P1.7: `metrics.py` + `evaluate` | 1h | Recall@K |
| P1.8: `recommender.py` + `save/load` | 1.5h | Class hoàn chỉnh |
| P1.9: `loader.py` + `cli.py` | 1h | CLI chạy |
| P1.10: `test_end_to_end.py` | 0.5h | E2E pass |
| **Tổng Phase 1** | **~11.5h** | **Baseline chạy được** |

### Phase 2: Chất lượng (nên có)

| Task | Ước tính |
|---|---|
| P2.1: `SparseAdam` | 1h |
| P2.2: Test suite đầy đủ (gradient, LSH, E2E) | 2h |
| P2.3: Benchmark scripts | 1h |
| P2.4: Cold-start handling (fallback vector cho item mới) | 1h |
| **Tổng Phase 2** | **~5h** |

### Phase 3: Tối ưu (tùy chọn)

| Task | Ước tính |
|---|---|
| P3.1: Vectorize backward hoàn toàn | 2h |
| P3.2: Profile + fix bottleneck | 2h |
| P3.3: HNSW-mini (nếu LSH recall thấp) | 4h |
| P3.4: C++ extension (nếu cần) | 2–4h |
| P3.5: CuPy (nếu cần GPU) | 2–4h |
| **Tổng Phase 3** | **~12–16h** |

**Tổng toàn bộ**: ~28–32h (chưa tính C++/GPU).

---

## 9. Tiêu chí nghiệm thu

### Phase 1
- [ ] `python cli.py train --users u.npz --items i.npz --interactions inter.jsonl` chạy không lỗi.
- [ ] Loss giảm qua các epoch.
- [ ] `python cli.py recommend` trả top-10 item IDs.
- [ ] `pytest tests/` pass 100%.
- [ ] Save → load → recommend cho kết quả giống nhau.
- [ ] Numerical gradient check pass (sai số < 1e-3).

### Phase 2
- [ ] Recall@10 trên val > 0.1 (synthetic data).
- [ ] Benchmark có số liệu memory + latency.
- [ ] Cold-start item (vector có sẵn, chưa có interaction) recommend được.
- [ ] `use_projector=False` hoạt động khi `D_u == D_i == emb_dim`.

### Phase 3
- [ ] Training nhanh hơn 2× so với Phase 1.
- [ ] Inference < 1 ms/request.
- [ ] Memory < 500 MB cho 1M item (không có embedding table).
- [ ] LSH recall > 0.8 (hoặc HNSW-mini).

---

## 10. Rủi ro & giảm thiểu

| Rủi ro | Giảm thiểu |
|---|---|
| Vector từ model của người dùng có dtype float64 | Cast sang float32 khi load |
| `D_u != D_i` | `use_projector=True` (bắt buộc) |
| `D_u == D_i == emb_dim` | `use_projector=False` → không có ma trận chiếu |
| Vector thay đổi theo thời gian | Retrain projector định kỳ; hoặc dùng `recommend(user_vec)` trực tiếp |
| User mới chưa có trong `user_vecs` | Fallback: trả popular items (global bias) |
| Item mới chưa có trong `item_vecs` | Không thể recommend (cần model của người dùng cung cấp vector) |
| LSH recall thấp | Over-fetch `k*10`, hoặc HNSW-mini |
| `np.add.at` chậm | Phase 3: `bincount`/`reduceat` |
| GCC 6.3 thiếu C++17 | Dùng C++11/14, hoặc cài MSYS2 GCC 13 |
| Overfit | Early stopping trên val Recall@K |
| Numerical instability | Stable sigmoid + log-sum-exp |
| Memory blow-up | `float32` + `int32` + CSR |
| GPU không nhanh hơn CPU | Chỉ dùng GPU khi batch lớn + math-heavy |

---

## 11. Tóm tắt

> **Hệ thống quyết định (decision system)** nhận **vector đã xử lý sẵn** từ model của người dùng:
> - **Không** encode, **không** tokenize, **không** hashing, **không** embedding table theo ID.
> - **Có** `Projector` (tùy chọn) để đưa vector về không gian chung.
> - **Có** Two-Tower (project + dot product) — học cách **chấm điểm**.
> - **Có** CSR, NegativeSampler, LSH, Trainer, Metrics.
> - **Memory embedding**: từ 256 MB → **~32 KB** (chỉ ma trận chiếu).
> - **Train speed**: nhanh hơn (matmul trực tiếp, không lookup).
>
> **Input**: `user_vecs: dict[int, ndarray]`, `item_vecs: dict[int, ndarray]`, `interactions: list[tuple]`.
> **Output**: `recommend(user_id, k) -> list[int]`, `score(user_id, item_id) -> float`.
>
> **Lộ trình**: Phase 1 (~11.5h) → Phase 2 (~5h) → Phase 3 (~12–16h).
>
> **Bắt đầu**: Phase 1, task P1.1 (`csr.py`).