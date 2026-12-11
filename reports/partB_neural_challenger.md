# Part B Stage 3 - Neural-network challenger

## Task 17 - Neural-network architecture

### Purpose

Task 17 defines a separate PyTorch neural-network challenger for the Stage 2 cancellation-risk task. The network consumes the exact fitted Stage 2 preprocessing output and is evaluated only as a challenger; the official cancellation classifier remains the Task 12/16 `LogisticRegression()` pipeline with the frozen 0.09 threshold. No training is performed in Task 17.

### Existing Stage 2 comparison-model reference

| Item | Frozen value |
| --- | --- |
| Selected approach | `A_logreg_default` (`LogisticRegression()` with default settings) |
| Mean CV PR-AUC | `0.265118297854` |
| Test PR-AUC (Stage 2 reporting figure, not recomputed here) | `0.329525204720` |
| Frozen cost-optimised threshold | `0.09` |

The neural network is a challenger and does not replace that classifier.

### Environment

| Item | Value |
| --- | --- |
| Python | `3.12.10` |
| PyTorch | `2.15.0+cpu` |
| Device | `cpu` |
| CUDA available | `False` |
| NumPy | `2.5.5` |
| Installation | `pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu` |

### Fitted preprocessing extraction

The trusted Stage 2 artefact is loaded and its fitted feature-engineering plus preprocessing steps are reused without refitting:

```python
cancel_pipeline = joblib.load('models/cancel_pipeline.joblib')
fitted_preprocessing = cancel_pipeline[:-1]  # steps: features, preprocess
Xt = fitted_preprocessing.transform(train.drop(columns=['cancelled']))
```

The transformed training matrix is `(9568, 32)` with dtype float64 for verification and float32 for PyTorch. All values are finite, the row count is 9568, and no prohibited feature (`refund_issued`, `delivery_time_min`, `cancelled`, `order_id`, `customer_id`, `is_value_outlier`) appears in the 32 transformed feature names.

### Actual input feature count

The neural-network input dimension is derived from the fitted preprocessing output: **32** features.

| # | Transformed feature name |
| ---: | --- |
| 1 | `num__items` |
| 2 | `num__order_value_inr` |
| 3 | `num__distance_km` |
| 4 | `num__prep_time_min` |
| 5 | `num__rider_load` |
| 6 | `num__promo_used` |
| 7 | `num__hour` |
| 8 | `num__is_peak_hour` |
| 9 | `num__hour_sin` |
| 10 | `num__hour_cos` |
| 11 | `num__restaurant_freq` |
| 12 | `num__distance_x_rain` |
| 13 | `num__rating` |
| 14 | `num__avg_prep_min` |
| 15 | `num__price_tier` |
| 16 | `cat__city_Delhi` |
| 17 | `cat__city_Hyderabad` |
| 18 | `cat__city_Mumbai` |
| 19 | `cat__city_Pune` |
| 20 | `cat__weather_heavy_rain` |
| 21 | `cat__weather_rain` |
| 22 | `cat__payment_mode_cod` |
| 23 | `cat__payment_mode_upi` |
| 24 | `cat__payment_mode_wallet` |
| 25 | `cat__cuisine_Chinese` |
| 26 | `cat__cuisine_Desserts` |
| 27 | `cat__cuisine_North Indian` |
| 28 | `cat__cuisine_Pizza` |
| 29 | `cat__cuisine_South Indian` |
| 30 | `cat__distance_band_medium` |
| 31 | `cat__distance_band_missing` |
| 32 | `cat__distance_band_short` |

### Architecture

| Order | Layer | Configuration | Output shape |
| ---: | --- | --- | --- |
| 1 | Linear | `in=32, out=64, bias=True` | `(batch, 64)` |
| 2 | BatchNorm1d | `64 features, affine=True` | `(batch, 64)` |
| 3 | ReLU | `inplace=False` | `(batch, 64)` |
| 4 | Linear | `in=64, out=32, bias=True` | `(batch, 32)` |
| 5 | BatchNorm1d | `32 features, affine=True` | `(batch, 32)` |
| 6 | ReLU | `inplace=False` | `(batch, 32)` |
| 7 | Linear | `in=32, out=1, bias=True` | `(batch, 1)` |

Batch normalisation is placed immediately after each hidden linear layer and before its ReLU (`Linear -> BatchNorm1d -> ReLU`, twice). Both BatchNorm layers use `affine=True`, so scale and shift are trainable. The output layer is a plain linear layer with neither batch normalisation nor a ReLU, and `forward` returns raw logits.

### Initialisation

| Component | Weight initialisation | Bias initialisation |
| --- | --- | --- |
| Linear 1, Linear 2, Output | `nn.init.kaiming_normal_(weight, mode='fan_in', nonlinearity='relu')` | `nn.init.zeros_(bias)` |
| BatchNorm 1, BatchNorm 2 | `nn.init.ones_(weight)` | `nn.init.zeros_(bias)` |

He (Kaiming) normal initialisation with `mode='fan_in'` and `nonlinearity='relu'` is the standard choice for ReLU networks: it draws each weight from a zero-mean normal distribution scaled to preserve activation variance through the rectifier, which reduces vanishing or exploding signals. Seed 42 is set before construction for reproducible verification.

### Raw-logit output

`forward` returns logits of shape `(batch_size, 1)` and deliberately applies no sigmoid. Later tasks can feed these logits directly to `BCEWithLogitsLoss`, which combines a sigmoid with binary cross-entropy in a numerically stable way. The logits shown below are therefore unnormalised and are not probabilities.

### Manual parameter count

| Component | Trainable-parameter formula | Count |
| --- | --- | ---: |
| Linear 1 | `32*64 + 64` | 2112 |
| BatchNorm 1 | `2*64` | 128 |
| Linear 2 | `64*32 + 32` | 2080 |
| BatchNorm 2 | `2*32` | 64 |
| Output | `32*1 + 1` | 33 |
| **Total** | sum of the components above | **4417** |

The manual formulas count linear weights and biases plus BatchNorm scale and shift. BatchNorm running statistics (`running_mean`, `running_var`, `num_batches_tracked`) are buffers, not trainable parameters, so they are excluded.

### Named parameters

| Parameter | Shape | Count |
| --- | --- | ---: |
| `fc1.weight` | `(64, 32)` | 2048 |
| `fc1.bias` | `(64,)` | 64 |
| `bn1.weight` | `(64,)` | 64 |
| `bn1.bias` | `(64,)` | 64 |
| `fc2.weight` | `(32, 64)` | 2048 |
| `fc2.bias` | `(32,)` | 32 |
| `bn2.weight` | `(32,)` | 32 |
| `bn2.bias` | `(32,)` | 32 |
| `out.weight` | `(1, 32)` | 32 |
| `out.bias` | `(1,)` | 1 |

### Parameter-count equality

- Manual total: **4417**.
- PyTorch total (`sum(p.numel() for p in model.parameters())`): **4417**.
- Equality assertion: **PASSED** (manual total == PyTorch total).
- Expected total for 32 input features: **4417**; matches: **YES**.

### Forward-pass smoke verification

Five deterministically selected real transformed training observations were passed through the untrained model with `model.eval()` and `torch.no_grad()`:

| Check | Result |
| --- | --- |
| Training row indices | `[0, 1, 2, 3, 4]` |
| Input shape | `(5, 32)` |
| Input dtype | `torch.float32` |
| Output shape | `(5, 1)` |
| All logits finite | `True` |
| Gradient tracking disabled | `True` |
| Model parameters unchanged | `True` |

| Training row index | Raw logit |
| ---: | ---: |
| 0 | -0.783685863018 |
| 1 | -0.464597523212 |
| 2 | 0.575456023216 |
| 3 | -0.865782022476 |
| 4 | -1.362769842148 |

These logits come from an untrained randomly initialised model. They are not meaningful cancellation predictions and no performance is evaluated.

### No training in Task 17

Task 17 only defines the architecture and verifies parameter counts and a forward pass. No optimiser, loss, DataLoader, training loop, scheduler, early stopping, checkpoint or test-set evaluation is part of this task.

### Completed artefacts unchanged

The Stage 2 pipelines, threshold, datasets and completed reports were only read. Integrity hashes observed during Task 17:

| Artefact | SHA-256 |
| --- | --- |
| `models/cancel_pipeline.joblib` | `ba60682f4897088b5f53d241452978009713d20d7e29fe38ec725330d3e427ab` |
| `models/cancel_threshold.json` | `76a79bcebfe86e5bae1255c6d9af6bf822968f50c1771718b171863b98d60f27` |
| `models/eta_pipeline.joblib` | `cb2dd05222c651efd9870bed6d27bf31aaacea364a1e95f82b6c6cee9de25dd0` |

`data/test.csv` was not loaded or evaluated in Task 17. No existing model was retrained and `README.md` was not modified.

### Concept notes

- **Why He initialisation for ReLU networks:** ReLU layers discard negative activations, roughly halving the variance that passes through. He initialisation compensates by scaling weights with the fan-in, keeping forward-activation and backward-gradient variance stable so deep ReLU stacks train reliably.
- **What batch normalisation does:** it standardises each mini-batch's hidden activations (subtracting the batch mean and dividing by the batch standard deviation), then applies a learnable scale and shift. This stabilises and speeds training; at inference it uses running statistics accumulated during training.
- **Why running statistics are not trainable parameters:** `running_mean` and `running_var` are updated by a fixed moving-average rule during forward passes and `num_batches_tracked` is a counter. They are stored as buffers, are not optimised by gradient descent, and therefore are not counted by `model.parameters()`.
- **Why raw logits later:** with `BCEWithLogitsLoss`, the sigmoid is fused into the loss, avoiding separate sigmoid-then-log steps that can overflow or underflow. Keeping `forward` logit-only also preserves a single stable training path and leaves probability conversion to inference time.

### Reproducibility (Task 17)

```powershell
.\.venv\Scripts\python.exe scripts\partB_neural_architecture.py
.\.venv\Scripts\python.exe tests\test_neural_architecture.py
```

## Task 18 - Weighted binary cross-entropy and Adam optimiser

### Purpose and scope

Task 18 configures the imbalance-aware loss and Adam optimiser for the Task 17 `CancelMLP`. It performs numerical loss verification and a gradient-only integration smoke check. It does not implement the Task 19 training loop, does not call `optimizer.step()`, does not train or save weights, and does not load or evaluate `data/test.csv`.

### Training class distribution

The distribution below was calculated from `data/train.csv` only:

| Partition | Rows | Negative (0) | Positive (1) | Positive rate |
| --- | ---: | ---: | ---: | ---: |
| Full training data | 9568 | 8942 | 626 | 0.065426421405 |

### Positive-class weighting

The reusable helper computes the weight from supplied fitting labels only:

```text
pos_weight = number_of_negative_labels / number_of_positive_labels
pos_weight = 8942 / 626 = 14.284345047923
```

The independent ratio calculation gives `14.284345047923` and matches the helper. The full-training weight **14.284345047923** is used only for Task 18 verification.

Task 19 must calculate the operational weight from its actual fitting partition, excluding validation labels. That future fitting partition weight may differ slightly from this full-training verification value; it must not be hardcoded, and the helper does not load any dataset internally.

### Weighted BCE loss configuration

| Item | Configuration |
| --- | --- |
| Loss | `nn.BCEWithLogitsLoss` |
| `pos_weight` | `torch.tensor([14.284345047923], dtype=torch.float32, device=cpu)` |
| `pos_weight` shape | `(1,)` |
| `pos_weight` dtype | `torch.float32` |
| `pos_weight` device | `cpu` |
| Reduction | `mean` |
| Model output | Raw logits of shape `(batch_size, 1)` |
| Target | Binary `float32` values of shape `(batch_size, 1)` |

Sigmoid is deliberately **not** applied before the loss. `BCEWithLogitsLoss` fuses sigmoid and binary cross-entropy into a numerically stable log-sum-exp calculation, avoiding a separate `log(sigmoid(z))` that can underflow or produce infinities. The model therefore keeps its Task 17 raw-logit output; sigmoid is used only when probabilities are needed for evaluation.

### Manual and PyTorch loss agreement

A deterministic synthetic example with both classes was used. The manual calculation implements the stable equivalent of:

```text
loss_i = -[w*y*log(sigmoid(z)) + (1-y)*log(1-sigmoid(z))]
```

| # | Raw logit z | Target y |
| ---: | ---: | ---: |
| 1 | -2.000000 | 0.0 |
| 2 | -0.500000 | 0.0 |
| 3 | 0.250000 | 1.0 |
| 4 | 1.500000 | 1.0 |

| Quantity | Value |
| --- | ---: |
| Unweighted BCE (PyTorch mean) | 0.344589442015 |
| Unweighted BCE (manual mean) | 0.344589442015 |
| Weighted BCE (PyTorch mean) | 0.733265817165 |
| Weighted BCE (manual mean) | 0.733265817165 |
| Unweighted absolute difference | 0.000e+00 |
| Weighted absolute difference | 0.000e+00 |

Numerical equality assertion: **PASSED** with `atol=1e-06`. The manual weighted mean and `BCEWithLogitsLoss` agree, and `reduction='none'` agrees with the manual per-example losses to `7.451e-08`.

### Positive/negative example weighting verification

| Example | Target | Unweighted loss | Weighted loss | Check |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.0 | 0.126928091049 | 0.126928091049 | unchanged |
| 2 | 0.0 | 0.474076986313 | 0.474076986313 | unchanged |
| 3 | 1.0 | 0.575939416885 | 1.727818250656 | x3.0 |
| 4 | 1.0 | 0.201413288713 | 0.604239881039 | x3.0 |

- Negative-example losses unchanged: **True** (maximum absolute difference `0.000e+00`).
- Positive-example losses multiplied by `pos_weight`: **True** (maximum absolute difference `0.000e+00`).

### Adam optimiser

The reusable Adam builder passes `model.parameters()` trainable tensors to `torch.optim.Adam` with the requested learning rate and weight decay, leaving all other Adam settings at installed PyTorch defaults:

| Setting | Actual value |
| --- | --- |
| Optimiser | `torch.optim.Adam` |
| Initial learning rate | `0.001` |
| Betas | `(0.9, 0.999)` |
| Epsilon | `1e-08` |
| Weight decay | `0.0` |
| AMSGrad | `False` |
| Trainable parameter tensors | `10` |
| Trainable parameter elements | `4417` |
| Every trainable parameter exactly once | **True** |

Adam is used because it maintains per-parameter first- and second-moment estimates, which gives stable adaptive steps for this small MLP without manual learning-rate tuning. `lr=0.001` is the standard conservative starting rate, and `weight_decay=0.0` keeps the baseline focused on the weighted loss rather than adding regularisation. No scheduler is introduced in Task 18.

### Integration smoke check

The fitted Stage 2 preprocessing was loaded from `models/cancel_pipeline.joblib` and reused without refitting. Only a small deterministic set of real training rows was transformed; the test set was not loaded.

| Check | Result |
| --- | --- |
| Training row indices | `[0, 1, 2, 3, 6, 12, 23, 62]` |
| Training labels | `[0, 0, 0, 0, 1, 1, 1, 1]` |
| Input feature count | `32` |
| Input shape | `(8, 32)` |
| Input dtype | `torch.float32` |
| Target shape | `(8, 1)` |
| Target dtype | `torch.float32` |
| Logits shape | `(8, 1)` |
| Logits dtype | `torch.float32` |
| Weighted loss | `9.943558692932` |
| Finite gradients | `True` (10/10 parameter tensors) |
| Gradient L2 norm | `29.047269821167` |
| Trainable parameters unchanged | `True` |
| Optimiser state entries after backward | `0` (no `optimizer.step()`) |
| Fresh disposable `CancelMLP` parameters | `4417` |

The batch contains both negative and positive labels. Backward propagation produced finite gradients for all ten trainable parameter tensors (4,417 elements), and every trainable parameter value remained unchanged because no optimiser step was taken.

### No training or test-set evaluation

No optimiser update, model training, DataLoader, validation split, scheduler, early stopping, checkpoint or weight save occurred in Task 18. `optimizer.step()` was not called, `models/cancel_mlp.pt` was not created, and `data/test.csv` was not loaded or evaluated.

### Frozen artefacts

Previously completed artefacts were read-only and remain unchanged:

| Artefact | SHA-256 |
| --- | --- |
| `models/cancel_pipeline.joblib` | `ba60682f4897088b5f53d241452978009713d20d7e29fe38ec725330d3e427ab` |
| `models/cancel_threshold.json` | `76a79bcebfe86e5bae1255c6d9af6bf822968f50c1771718b171863b98d60f27` |
| `models/eta_pipeline.joblib` | `cb2dd05222c651efd9870bed6d27bf31aaacea364a1e95f82b6c6cee9de25dd0` |
| `reports/partB_cancel_risk.md` (normalized LF) | `3bf40c3581c201057b5f5499e20ba930eda271cddb53dd8ab0b60e46f57a7386` |

The frozen Stage 2 threshold remains `0.09`. Task 17's architecture and 4,417-parameter count are preserved.

### Environment

| Item | Value |
| --- | --- |
| Python | `3.12.10` |
| PyTorch | `2.15.0+cpu` |
| Device | `cpu` |

### Reproducibility (Task 18)

```powershell
.\.venv\Scripts\python.exe scripts\partB_neural_loss_optimizer.py
.\.venv\Scripts\python.exe tests\test_neural_loss_optimizer.py
```

## Task 19 - DataLoader, validation split and training loop

### Purpose and scope

Task 19 creates a reproducible stratified fitting/validation split from `data/train.csv` only, reuses the fitted Stage 2 preprocessing without refitting, builds PyTorch `DataLoader` objects, and verifies a reusable five-step training loop plus a gradient-free validation loop over exactly two demonstration epochs. It does not perform final 60-epoch training, threshold tuning, scheduler/early-stopping selection, checkpoint saving, or test-set evaluation.

### Stratified validation split

The split uses `sklearn.model_selection.train_test_split` on original row indices with `test_size=0.2`, `stratify=cancelled`, and `random_state=42`. Original indices and `order_id` values are preserved for alignment checks.

| Partition | Rows | Negative (0) | Positive (1) | Positive rate |
| --- | ---: | ---: | ---: | ---: |
| Full training data (`data/train.csv`) | 9568 | 8942 | 626 | 0.065426421405 |
| Fitting partition | 7654 | 7153 | 501 | 0.065455970734 |
| Validation partition | 1914 | 1789 | 125 | 0.065308254963 |

Checks: no index overlap, no `order_id` overlap, both classes present in both partitions, combined partitions cover all original training rows, and the same seed reproduces identical indices.

### Preprocessing reuse and limitation

The fitted Stage 2 pipeline is loaded and only its preprocessing steps are reused:

```python
cancel_pipeline = joblib.load('models/cancel_pipeline.joblib')
fitted_preprocessing = cancel_pipeline[:-1]  # steps: features, preprocess
X_fit = fitted_preprocessing.transform(fit_frame.drop(columns=['cancelled']))
X_val = fitted_preprocessing.transform(val_frame.drop(columns=['cancelled']))
```

No `fit()` or `fit_transform()` is called. The transformed matrices are converted to dense NumPy float32 arrays and then CPU PyTorch tensors.

Assignment-prescribed limitation: the reused Stage 2 preprocessing was fitted on the complete original training dataset before this Task 19 split, so its fitted statistics include rows that now belong to the internal validation partition. This is documented and preserved because the task requires reusing the existing fitted preprocessing; Task 20 must not refit preprocessing to alter this protocol. The neural network and fitting loss weight still use only fitting-partition observations/labels.

### Tensor shapes and dtypes

| Tensor | Shape | dtype |
| --- | --- | --- |
| `X_fit` | `(7654, 32)` | `torch.float32` |
| `y_fit` | `(7654, 1)` | `torch.float32` |
| `X_val` | `(1914, 32)` | `torch.float32` |
| `y_val` | `(1914, 1)` | `torch.float32` |

Input feature count from fitted preprocessing: **32**. Feature/target alignment was verified against preserved fitting/validation labels, values are finite, targets are binary float32, and tensors are on CPU.

### Fitting-derived positive-class weight

```text
pos_weight = fitting_negative_count / fitting_positive_count
pos_weight = 7153 / 501 = 14.277445109780
```

The full-training verification weight from Task 18 was `14.284345047923` (`8942/626`). The Task 19 operational weight is recalculated from fitting labels only and is **14.277445109780**. Validation/test labels are not used for weight calculation. The same fitting-derived weight is used in the validation loss criterion for comparable loss values.

### DataLoader configuration

| Loader | batch_size | shuffle | drop_last | num_workers | generator seed |
| --- | ---: | --- | --- | ---: | --- |
| Training | 256 | `True` | `False` | 0 | `42` |
| Validation | 256 | `False` | `False` | 0 | n/a |

| Loader | Batches | Last batch size | Total observations covered |
| --- | ---: | ---: | ---: |
| Training | 30 | 230 | 7654 |
| Validation | 8 | 122 | 1914 |

Training rows were shuffled across mini-batches (`train_shuffled_observed=True`) while feature/label alignment was preserved. Validation order remained stable (`validation_order_stable=True`).

### Training loop (five required steps)

```python
model.train()
for X_batch, y_batch in train_loader:
    optimizer.zero_grad()          # 1
    logits = model(X_batch)        # 2
    loss = criterion(logits, y_batch)  # 3
    loss.backward()                # 4
    optimizer.step()               # 5
```

The criterion is the fitting-derived weighted `BCEWithLogitsLoss`; no sigmoid is applied before loss. Epoch loss is aggregated as a sample-weighted mean (`sum(batch_loss * batch_size) / total_examples`), not an unweighted mean of batch means.

### Gradient-free validation procedure

```python
model.eval()
with torch.no_grad():
    logits = model(X_batch)
    val_loss = criterion(logits, y_batch)
    probs = torch.sigmoid(logits)
```

Validation performs forward passes only (no backward pass, no optimizer step). Probabilities are computed with `torch.sigmoid` after loss calculation for PR-AUC reporting. PR-AUC is computed once across all validation observations (`sklearn.metrics.average_precision_score`), not by averaging per-batch PR-AUC values.

### Two-epoch demonstration

A fresh seeded `CancelMLP` was trained for exactly two epochs as a loop-verification run only. Task 20 must start from a fresh seeded model and reuse these helpers.

| Epoch | Training loss | Validation loss | Validation PR-AUC | Learning rate | Train examples | Optimizer updates |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.316608347530 | 1.214373999255 | 0.145516727636 | 0.001 | 7654 | 30 |
| 2 | 1.160977169058 | 1.146932950090 | 0.170635857592 | 0.001 | 7654 | 30 |

Total optimizer updates: **60** (expected 60 for 30 batches/epoch x 2 epochs).

### Verification evidence

| Check | Result |
| --- | --- |
| Trainable parameter changed from initialization | `True` (`fc1.weight`) |
| BatchNorm buffers changed during training (expected) | `True` |
| Validation parameters unchanged after eval | `True` |
| Validation BatchNorm buffers unchanged after eval | `True` |
| Gradient tracking during eval | disabled via `torch.no_grad()` (no backward/optimizer step) |
| All train/val metrics finite | `True` |
| Test set evaluated | `False` (`data/test.csv` not loaded) |
| Demonstration weights saved | `False` (`models/cancel_mlp.pt` not created) |

These two epochs are only a wiring/sanity demonstration. No final model selection, threshold optimisation, early stopping, or full 60-epoch training was performed.

### Frozen artefacts

| Artefact | SHA-256 |
| --- | --- |
| `models/cancel_pipeline.joblib` | `ba60682f4897088b5f53d241452978009713d20d7e29fe38ec725330d3e427ab` |
| `models/cancel_threshold.json` | `76a79bcebfe86e5bae1255c6d9af6bf822968f50c1771718b171863b98d60f27` |
| `models/eta_pipeline.joblib` | `cb2dd05222c651efd9870bed6d27bf31aaacea364a1e95f82b6c6cee9de25dd0` |
| `reports/partB_cancel_risk.md` (normalized LF) | `3bf40c3581c201057b5f5499e20ba930eda271cddb53dd8ab0b60e46f57a7386` |

### Environment

| Item | Value |
| --- | --- |
| Python | `3.12.10` |
| PyTorch | `2.15.0+cpu` |
| NumPy | `2.5.5` |
| pandas | `3.1.2` |
| Device | `cpu` |

### Reproducibility (Task 19)

```powershell
.\.venv\Scripts\python.exe scripts\partB_neural_training.py
.\.venv\Scripts\python.exe tests\test_neural_training.py
```
