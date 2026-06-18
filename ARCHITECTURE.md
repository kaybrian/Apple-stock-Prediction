# LSTM Time Series Forecasting - Architecture Documentation

## 1. System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                      Data Pipeline                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Yahoo Finance API                                               │
│         ↓                                                         │
│  Raw AAPL Data (1990-2026)                                       │
│         ↓                                                         │
│  Data Validation & Cleaning                                      │
│         ↓                                                         │
│  Train/Test Split (80/20)                                        │
│         ↓                                                         │
│  MinMax Normalization (0-1)                                      │
│         ↓                                                         │
│  Sequence Generation (40-day windows)                            │
│         ↓                                                         │
│  PyTorch Tensor Conversion                                       │
│         ↓                                                         │
│  DataLoader Batching (32 samples)                                │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────────┐
│                   LSTM Neural Network                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Input: (batch_size=32, seq_len=40, features=1)                 │
│         ↓                                                         │
│  LSTM Layer 1 (128 units, dropout=0.2)                           │
│         ↓                                                         │
│  LSTM Layer 2 (128 units, dropout=0.2)                           │
│         ↓                                                         │
│  LSTM Layer 3 (128 units, no dropout)                            │
│         ↓                                                         │
│  Extract Last Hidden State: (batch_size, 128)                    │
│         ↓                                                         │
│  Linear Layer: (128 → 1)                                         │
│         ↓                                                         │
│  Output: (batch_size, 1) - Price predictions                     │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────────┐
│                   Training & Optimization                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Loss Calculation: MSE(predicted, actual)                        │
│         ↓                                                         │
│  Backpropagation                                                 │
│         ↓                                                         │
│  Gradient Descent (Adam optimizer)                               │
│         ↓                                                         │
│  Parameter Update                                                │
│         ↓                                                         │
│  Repeat for 100 epochs                                           │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────────┐
│                    Forecasting & Evaluation                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  30-Day Forward Prediction                                       │
│         ↓                                                         │
│  Inverse Transform to Original Scale                             │
│         ↓                                                         │
│  Calculate RMSE & R² Metrics                                     │
│         ↓                                                         │
│  Visualization & Analysis                                        │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

## 2. Detailed Model Architecture

### 2.1 Input Specification

```python
class LSTMModel(nn.Module):
    Input Shape: (batch_size, sequence_length, input_size)
    - batch_size: 32 (number of sequences per batch)
    - sequence_length: 40 (days of history per sequence)
    - input_size: 1 (only stock price feature)
    
    Total Input Parameters: 32 × 40 × 1 = 1,280 values per batch
```

### 2.2 LSTM Layers

#### Layer 1: First LSTM
```
Configuration:
- Input Size: 1
- Hidden Size: 128
- Batch First: True
- Dropout: 0.2

Parameters:
- Total LSTM params: 4 × (1 + 128 + 1) × 128 = ~67,584
  (4 gates: input, forget, cell, output)

Output Shape: (batch_size=32, seq_length=40, hidden_size=128)
```

#### Layer 2: Second LSTM
```
Configuration:
- Input Size: 128 (from Layer 1 output)
- Hidden Size: 128
- Dropout: 0.2

Parameters:
- Total LSTM params: 4 × (128 + 128 + 1) × 128 = ~131,584

Output Shape: (batch_size=32, seq_length=40, hidden_size=128)
```

#### Layer 3: Third LSTM
```
Configuration:
- Input Size: 128 (from Layer 2 output)
- Hidden Size: 128
- No Dropout

Parameters:
- Total LSTM params: 4 × (128 + 128 + 1) × 128 = ~131,584

Output Shape: (batch_size=32, seq_length=40, hidden_size=128)
```

### 2.3 Output Layer

```python
# Extract last time step output
lstm_out[:, -1, :]  # Shape: (batch_size=32, hidden_size=128)

# Linear transformation
Linear(in_features=128, out_features=1)
- Parameters: 128 × 1 + 1 (bias) = 129

# Final Output Shape: (batch_size=32, output_size=1)
```

### 2.4 Total Model Parameters

```
Layer 1 LSTM:    ~67,584
Layer 2 LSTM:    ~131,584
Layer 3 LSTM:    ~131,584
Output Linear:   129
─────────────────────────
Total:           ~330,881 parameters
```

## 3. Data Preprocessing Pipeline

### 3.1 Data Collection

```python
# Download historical AAPL data
df = yf.download('AAPL', start='1990-01-01', end=today)
# Attributes: Open, High, Low, Close, Volume, Adj Close

# Extract Open price (target variable)
data = df['Open'].values  # Shape: (~9000,) days
```

### 3.2 Train/Test Split

```python
# 80/20 Split
total_samples = len(df)
training_data_len = ceil(total_samples × 0.8)
training_data_len ≈ 7,200 days (28 years)
testing_data_len ≈ 1,800 days (7 years)
```

### 3.3 MinMax Normalization

```python
# Scale to [0, 1]
scaler = MinMaxScaler(feature_range=(0, 1))

# For training data
scaled_train = scaler.fit_transform(dataset_train)
# Learns: min_price, max_price from training set

# For test data
scaled_test = scaler.fit_transform(dataset_test)
# Learns: separate min/max from test set
```

### 3.4 Sequence Creation

#### Training Sequences
```python
sequence_length = 40  # 40-day lookback window

# Example: Create sequences
X_train = [scaled_train[0:40],     # First 40 days
           scaled_train[1:41],     # Days 1-41
           scaled_train[2:42],     # Days 2-42
           ...]                    # ...

y_train = [scaled_train[40],       # Day 41
           scaled_train[41],       # Day 42
           scaled_train[42],       # Day 43
           ...]                    # ...

# Shapes:
X_train.shape = (7160, 40, 1)      # 7160 sequences
y_train.shape = (7160, 1)          # 7160 targets
```

#### Test Sequences
```python
sequence_length = 30  # 30-day lookback for predictions

X_test.shape = (1770, 30, 1)
y_test.shape = (1770, 1)
```

### 3.5 PyTorch Tensor Conversion

```python
# Convert to torch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)

# Create DataLoader for batching
train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=32,
    shuffle=True
)
# Creates 7160 / 32 ≈ 224 batches per epoch
```

## 4. Training Process

### 4.1 Training Loop Architecture

```python
for epoch in range(num_epochs):  # 100 epochs
    
    # Training Phase
    model.train()
    total_loss = 0.0
    
    for batch_X, batch_y in train_loader:  # 224 batches
        
        # Forward pass
        predictions = model(batch_X)
        
        # Compute loss
        loss = MSELoss(predictions, batch_y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Update parameters
        optimizer.step()
        
        total_loss += loss.item()
    
    # Evaluation Phase
    model.eval()
    test_loss = 0.0
    
    with torch.no_grad():
        for batch_X_test, batch_y_test in test_loader:
            predictions = model(batch_X_test)
            loss = MSELoss(predictions, batch_y_test)
            test_loss += loss.item()
```

### 4.2 Loss Function: Mean Squared Error

```python
# MSE = (1/N) × Σ(ŷ - y)²
# Where:
# - N = number of samples
# - ŷ = predicted value
# - y = actual value

loss_fn = nn.MSELoss(reduction='mean')

# Example:
# Predicted: [0.45]
# Actual:    [0.48]
# MSE:       (0.45 - 0.48)² = 0.0009
```

### 4.3 Optimizer: Adam

```python
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Adam Hyperparameters:
# - learning_rate (lr): 0.001
# - beta1: 0.9 (exponential decay for 1st moment)
# - beta2: 0.999 (exponential decay for 2nd moment)
# - epsilon: 1e-8 (small constant for numerical stability)

# Adam Advantages:
# 1. Adaptive learning rates per parameter
# 2. Combines momentum and RMSprop
# 3. Works well with sparse data
# 4. Computationally efficient
```

## 5. Forecasting Strategy

### 5.1 30-Day Forward Prediction

```python
# Initialize with last test sequence
historical_data = X_test[-1, :, 0]  # Last 30 known prices

forecasted_values = []

for step in range(30):
    # Prepare input
    input_tensor = torch.tensor(
        historical_data.reshape(1, -1, 1),
        dtype=torch.float32
    )
    
    # Predict next price
    predicted = model(input_tensor)  # Shape: (1, 1)
    
    # Extract value
    next_price = predicted.detach().cpu().item()
    forecasted_values.append(next_price)
    
    # Roll window forward
    historical_data = np.roll(historical_data, shift=-1)
    historical_data[-1] = next_price  # Add new prediction
```

### 5.2 Inverse Transformation

```python
# Predictions are in normalized [0, 1] range
# Convert back to original price scale

forecasted_prices = scaler.inverse_transform(
    np.array(forecasted_values).reshape(-1, 1)
)

# Example:
# Normalized: [0.45, 0.47, 0.49]
# Original:   [$185.30, $192.45, $201.20]
```

## 6. Evaluation Metrics

### 6.1 Root Mean Squared Error (RMSE)

```python
# RMSE = √[(1/N) × Σ(ŷ - y)²]
rmse = np.sqrt(mean_squared_error(y_test, predictions))

# Interpretation:
# - RMSE = 0.02 → Average error of ±2% in normalized scale
# - RMSE = 0.05 → Average error of ±5% in normalized scale
# - Lower RMSE = Better predictions

# Example:
# If price range is $150-$200 (span of $50):
# RMSE = 0.02 × $50 = $1.00 (±$1 average error)
```

### 6.2 R² Score (Coefficient of Determination)

```python
# R² = 1 - (SS_res / SS_tot)
# Where:
# - SS_res = Σ(y - ŷ)² (residual sum of squares)
# - SS_tot = Σ(y - ȳ)² (total sum of squares)
# - ȳ = mean of actual values

r2 = r2_score(y_test, predictions)

# Interpretation:
# - R² = 1.0  → Perfect predictions
# - R² = 0.9  → 90% of variance explained
# - R² = 0.5  → 50% of variance explained
# - R² = 0.0  → Model predictions equal mean
# - R² < 0.0  → Model worse than simple mean baseline

# For stock prices:
# - R² = 0.7-0.9 → Good performance
# - R² = 0.5-0.7 → Moderate performance
# - R² < 0.5 → Poor performance
```

## 7. Device Management

### 7.1 Automatic GPU Detection

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# This enables:
# - Automatic GPU utilization if available
# - Fallback to CPU if GPU not available
# - Significant speedup on GPU (~10-100x faster)
```

### 7.2 Data Transfer

```python
# Move tensors to device
batch_X, batch_y = batch_X.to(device), batch_y.to(device)

# Model on device
model = model.to(device)

# Results back to CPU for NumPy
predictions = model(x).detach().cpu().numpy()
```

## 8. Hyperparameter Tuning Guide

### 8.1 Sequence Length

```python
# 30-40 days: Balance between complexity and information
# < 20 days: Too little historical context
# > 60 days: May include irrelevant old data
# Best practice: 20-50 days
```

### 8.2 Hidden Size

```python
# 64:   Smaller, faster, less capacity
# 128:  Good balance (current choice)
# 256:  Larger, slower, more capacity
# 512+: Risk of overfitting

# Trade-off: Capacity vs. Computational Cost
```

### 8.3 Number of Layers

```python
# 1 layer:   Simple patterns, fast training
# 2 layers:  Good for most tasks
# 3 layers:  Deep patterns (current choice)
# 4+ layers: Risk of vanishing gradients
```

### 8.4 Dropout Rate

```python
# 0.0:   No regularization, high overfitting risk
# 0.2:   Light regularization (current choice)
# 0.5:   Strong regularization
# 0.8:   Very strong, may hurt learning

# Recommendation: 0.2-0.5 for most tasks
```

### 8.5 Learning Rate

```python
# 0.0001: Very slow convergence
# 0.001:  Good balance (current choice)
# 0.01:   Risk of overshooting
# 0.1+:   May diverge

# Adam is forgiving with learning rates
```

### 8.6 Batch Size

```python
# 16:    Slower, noisier gradients, more iterations
# 32:    Good balance (current choice)
# 64:    Faster, smoother gradients
# 128+:  May miss local optima

# Larger batch: Faster training, less noise
# Smaller batch: Better generalization, slower training
```

## 9. Computational Complexity

### 9.1 Time Complexity per Epoch

```
For each epoch:
- Forward pass:     O(N × T × H²) where N=samples, T=time steps, H=hidden
- Backward pass:    O(N × T × H²)
- Total per epoch:  O(N × T × H²)

With our dimensions:
- N = 7160 samples
- T = 40 time steps
- H = 128 hidden units
- Complexity: ~7160 × 40 × 128² ≈ 4.7 billion operations/epoch
- With 100 epochs: ~470 billion operations

GPU (CUDA): ~5-10 minutes
CPU: ~2-5 hours
```

### 9.2 Space Complexity

```
Model weights:        ~330KB
Training tensors:     ~100MB
Optimizer states:     ~100MB
Batch memory:         ~32MB (32 sequences × 40 steps × 1 feature)
────────────────────────────
Total GPU memory:     ~400MB
CPU memory:           ~500MB
```

## 10. Common Pitfalls and Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| RMSE not decreasing | Poor initialization | Use different random seeds |
| Very high RMSE | Learning rate too high | Reduce lr to 0.0001 |
| RMSE plateaus | Underfitting | Increase hidden_size or layers |
| Memory error | Batch size too large | Reduce batch_size or sequence_length |
| Predictions flat | Gradient vanishing | Use LayerNorm or smaller learning rate |
| Overfitting | Model too complex | Increase dropout or reduce hidden_size |

---

## References

- Hochreiter & Schmidhuber (1997): Long Short-Term Memory
- Kingma & Ba (2014): Adam Optimizer
- Goodfellow et al. (2016): Deep Learning textbook
- PyTorch Documentation: https://pytorch.org/docs

---

**Last Updated**: June 2026  
**Model Type**: LSTM Neural Network  
**Framework**: PyTorch 2.2.2
