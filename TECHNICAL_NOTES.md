# Technical Implementation Notes

## Implementation Details and Best Practices

### 1. Key Implementation Decisions

#### 1.1 Why LSTM over Other Models?

```
Comparison Matrix:

                Traditional NN    RNN    LSTM    GRU    Transformer
────────────────────────────────────────────────────────────────────
Sequence Handling      ✗           ✓      ✓✓     ✓✓      ✓✓
Long-term Dependencies ✗           ✗      ✓✓     ✓✓      ✓✓
Training Speed         ✓✓          ✓      ✓      ✓✓      ✓
Interpretability       ✓           ✓      ✓      ✓       ✗
Implementation         Simple      Simple  Moderate Complex

Choice: LSTM ✓
Reason: Perfect balance for this project
```

#### 1.2 Why Multi-Layer LSTM?

```python
# Layer 1: Learns short-term patterns
# - Day-to-day price movements
# - Immediate trends

# Layer 2: Captures medium-term patterns
# - Weekly/monthly trends
# - Medium-term volatility

# Layer 3: Models long-term patterns
# - Seasonal trends
# - Structural market changes

# Result: Hierarchical feature extraction
```

#### 1.3 Dropout for Regularization

```python
# Problem: Overfitting to training data
# Solution: Dropout with 0.2 rate

# How it works:
# - During training: Randomly drop 20% of connections
# - Prevents co-adaptation of neurons
# - Improves generalization

# Not applied to last layer:
# - Preserve final decision-making capability
# - Already using MSE loss for regularization
```

### 2. Data Handling Specifics

#### 2.1 Why MinMax Scaling to [0, 1]?

```python
# Benefits for Neural Networks:
# 1. Gradient Flow: Prevents vanishing/exploding gradients
# 2. Faster Training: Optimizers work better with normalized data
# 3. Fair Weighting: All features contribute equally
# 4. Stability: Avoids numerical overflow

# Formula:
# x_scaled = (x - x_min) / (x_max - x_min)

# Example:
# Original price: $150-$200 range
# Scaled: 0.0-1.0 range

# Important: Fit scaler on TRAINING data only
# Apply same scaler to test data
```

#### 2.2 Sequence Creation Strategy

```python
# Overlapping sequences maximize data utilization:

Day 1  2  3  ... 40 | 41
[X] [X] [X] ... [X] | [Y]   → First sequence
   [X] [X] [X] ... [X] | [Y]   → Second sequence (overlap of 39 days)
      [X] [X] [X] ... [X] | [Y]  → Third sequence

# Benefit: 7,160 training examples from ~7,200 days
# Trade-off: Sequences are not independent
# Solution: Shuffle batches during training
```

#### 2.3 Train/Test Split Rationale

```python
# 80/20 Split (7,200 train / 1,800 test)
# ├─ Balance between:
# │  ├─ Enough training data for deep learning
# │  ├─ Enough test data for reliable metrics
# │  └─ Temporal integrity (chronological split)
# │
# └─ Prevents look-ahead bias
#    └─ Test data always comes after training data
#       (realistic scenario for time series)

# NOT random split (would break temporal structure)
# Time series requires chronological split
```

### 3. Model Architecture Decisions

#### 3.1 Batch-First Processing

```python
# batch_first=True configuration:
# Input shape: (batch_size, seq_length, features)
# Default: (seq_length, batch_size, features)

# Why batch-first?
# - More intuitive shape interpretation
# - Easier debugging
# - Matches DataLoader output format
# - Better memory layout for modern GPUs

# Our shape: (32, 40, 1)
# Batch of 32 sequences
# Each sequence has 40 time steps
# Each time step has 1 feature
```

#### 3.2 Why Extract Last Hidden State?

```python
# LSTM output for each sequence:
# Shape: (batch_size, seq_length, hidden_size)
# = (32, 40, 128) = 163,840 values

# We only use the LAST timestep:
# lstm_out[:, -1, :]
# Shape: (32, 128) = 4,096 values

# Why?
# - Last hidden state contains all temporal information
# - Compressed representation after 40 steps of LSTM
# - Only last state predicts the next value
# - Other outputs redundant for single-step forecasting
```

#### 3.3 Linear Output Layer

```python
# Final layer: Linear(128 → 1)
# Transforms 128 hidden features to 1 prediction

# Why linear?
# - Single output value (next day price)
# - Regression task (not classification)
# - No activation needed (price can be any value)

# No softmax: Not classification
# No ReLU: Price can be negative after denormalization
# No tanh: Already in (0,1) normalized range
```

### 4. Training Dynamics

#### 4.1 Loss Curve Interpretation

```
Ideal Scenario:

Loss
 │     Training Loss
 │    /
 │   /  Test Loss
 │  /  /
 │ / _/
 │/
 └────────────────────────────→ Epoch

Interpretation:
✓ Both curves decrease
✓ Gap between curves stable (good generalization)
✓ Convergence around epoch 50-80
```

#### 4.2 Common Loss Curve Patterns

```
Underfitting:          Overfitting:           Good Fit:
Loss                   Loss                   Loss
 │ ▬▬▬▬▬▬              │    ╱ Training        │ ╱╲
 │ (High, flat)        │   ╱  Test            │╱   ╲
 │                     │  ╱    (diverging)    │      ▬▬
 │                     │ ╱
 └────────→Epoch       └────────→Epoch        └────────→Epoch

Solution:              Solution:              Status:
- More epochs          - More dropout         All good!
- Larger model         - Reduce layer size
- More data            - Add regularization
```

#### 4.3 Optimizer Step-by-Step

```python
# Training step breakdown:

1. Forward Pass
   predictions = model(batch_X)
   # Shape: (32, 1)

2. Loss Calculation
   loss = MSELoss(predictions, batch_y)
   # Single scalar value

3. Clear Previous Gradients
   optimizer.zero_grad()
   # Prevents gradient accumulation

4. Backward Pass (Backpropagation)
   loss.backward()
   # Computes gradients for all parameters
   # Using chain rule through network

5. Update Parameters
   optimizer.step()
   # Adam update rule:
   # θ_new = θ_old - α × m_t / (√v_t + ε)
   # where m_t and v_t are moving averages
```

### 5. Prediction Generation

#### 5.1 Rolling Window Forecasting

```python
# Step 1: Initialize with recent history
history = [p_t-39, p_t-38, ..., p_t-1, p_t]  # 40 days

# Step 2: Predict next value
prediction_1 = model(history)  # Output: price for day t+1

# Step 3: Update history (roll window)
history = [p_t-38, p_t-37, ..., p_t, prediction_1]

# Step 4: Repeat 30 times
for i in range(30):
    prediction_i = model(history)
    history.append(prediction_i)
    history = history[1:]  # Keep only last 40 values

# Result: 30 future price predictions

# Pros:
# ✓ Uses learned pattern propagation
# ✓ Generates coherent sequences

# Cons:
# ✗ Error accumulation (each prediction uses previous prediction)
# ✗ Uncertainty increases with forecast horizon
```

#### 5.2 Denormalization Process

```python
# Predictions are in normalized [0, 1] range
# Original: $150-$200 (80 price units)

# Formula:
# original = normalized × (x_max - x_min) + x_min
# original = normalized × 80 + 150

# Example:
# Normalized prediction: 0.625
# Original: 0.625 × 80 + 150 = $200

# Critical: Use SAME scaler object for all denormalization
# Different scaler → Wrong denormalization
```

### 6. Performance Optimization

#### 6.1 Memory Usage Optimization

```python
# Current configuration:
# - Batch size: 32 (optimal balance)
# - Sequence length: 40 (30-40 recommended)
# - Hidden size: 128 (capacity vs speed)

# If hitting OOM (Out of Memory):
Option 1: Reduce batch_size (24 or 16)
Option 2: Reduce sequence_length (20 or 30)
Option 3: Reduce hidden_size (64)
Option 4: Use gradient accumulation (process in smaller batches, accumulate gradients)

# Batch size reduction example:
# 32 → 16: Cuts memory by ~50%, but slower training
```

#### 6.2 Training Speed Optimization

```python
# Current: ~5-10 minutes (GPU) / ~2-5 hours (CPU)

# Speedup techniques:
1. Use GPU (10-100x faster than CPU)
2. Increase batch_size (larger gradient batches)
3. Reduce num_epochs (early stopping)
4. Reduce sequence_length
5. Use mixed precision (float16 + float32)

# Example: Setting early stopping
if test_loss not improving for 10 epochs:
    break  # Save time, prevent overfitting
```

### 7. Validation and Testing Strategy

#### 7.1 Evaluation Process

```python
# Phase 1: Generate predictions on test set
model.eval()
with torch.no_grad():
    for each test sequence:
        prediction = model(sequence)
        store prediction

# Phase 2: Calculate metrics
rmse = √(mean((predictions - actuals)²))
r2 = 1 - (sum_squared_residuals / total_sum_squares)

# Phase 3: Visual inspection
plt.plot(actuals, label='Actual')
plt.plot(predictions, label='Predicted')
# Look for systematic errors
```

#### 7.2 Cross-Validation Considerations

```python
# Standard approach not ideal for time series:
# ✗ Random k-fold: Breaks temporal order
# ✗ Stratified fold: Not applicable to prices

# Better approach for time series:
# ✓ Walk-forward validation
# ✓ Time-series CV with expanding window

# Implementation:
fold_1: Train on [0:1000]    Test on [1000:1500]
fold_2: Train on [0:1500]    Test on [1500:2000]
fold_3: Train on [0:2000]    Test on [2000:2500]
...

# Each fold expands training window
# Realistic time-series validation
```

### 8. Troubleshooting Guide

#### 8.1 NaN Loss Values

```python
# Causes:
1. Learning rate too high
2. Input data contains NaN
3. Gradient explosion

# Solutions:
# Check for NaN in data
assert not np.isnan(X_train).any(), "NaN in training data"

# Reduce learning rate
lr = 0.0001  # Instead of 0.001

# Gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

#### 8.2 CUDA Out of Memory

```python
# Error: RuntimeError: CUDA out of memory

# Solutions (in order of severity):
1. batch_size = 16  # Reduce by 50%
2. sequence_length = 30  # From 40
3. hidden_size = 64  # From 128
4. num_layers = 2  # From 3
5. model.cpu()  # Fall back to CPU

# Check GPU memory:
print(torch.cuda.memory_allocated() / 1e9, "GB")  # GB used
```

#### 8.3 Poor Predictions

```python
# Issue: RMSE high, R² low

# Diagnose:
1. Check loss curve
   - Plateaued? Increase learning rate
   - Noisy? Increase batch size
   - High? Increase model capacity

2. Check data quality
   - Missing values? Interpolate
   - Outliers? Remove or cap
   - Scaling correct? Verify

3. Check prediction visualization
   - Flat line? Model underfitting
   - Wrong scale? Denormalization error
   - Lag? Sequence length too short

# Quick fixes:
- Increase hidden_size: 128 → 256
- Increase num_layers: 3 → 4
- Decrease dropout: 0.2 → 0.1
- Increase learning_rate: 0.001 → 0.002
```

### 9. Production Considerations

#### 9.1 Model Saving and Loading

```python
# Save model
torch.save(model.state_dict(), 'model.pth')

# Load model
model = LSTMModel(input_size=1, hidden_size=128, 
                  num_layers=3, output_size=1)
model.load_state_dict(torch.load('model.pth'))
model.eval()

# Save scaler (important!)
import pickle
pickle.dump(scaler, open('scaler.pkl', 'wb'))

# Load scaler
scaler = pickle.load(open('scaler.pkl', 'rb'))
```

#### 9.2 Real-Time Prediction Pipeline

```python
# For deployment:

def predict_next_price(recent_prices):
    """
    recent_prices: list of last 40 normalized prices
    """
    tensor = torch.tensor(recent_prices, dtype=torch.float32)
    tensor = tensor.reshape(1, -1, 1).to(device)
    
    with torch.no_grad():
        prediction = model(tensor)
    
    normalized = prediction.item()
    original = scaler.inverse_transform([[normalized]])[0][0]
    
    return original
```

### 10. Monitoring and Metrics

#### 10.1 Key Metrics to Track

```python
# Training Metrics:
- Training loss (should decrease)
- Test loss (should decrease)
- Loss ratio: test_loss / train_loss (should be ~1.0 ± 0.1)

# Prediction Metrics:
- RMSE (lower is better)
- R² score (higher is better)
- Mean Absolute Error (MAE)
- Mean Absolute Percentage Error (MAPE)

# Efficiency:
- Training time per epoch
- Total memory usage
- GPU utilization
```

#### 10.2 Early Stopping Implementation

```python
# Stop training if test loss doesn't improve
patience = 10
best_loss = float('inf')
patience_counter = 0

for epoch in range(num_epochs):
    # Training...
    
    if test_loss < best_loss:
        best_loss = test_loss
        patience_counter = 0
        torch.save(model.state_dict(), 'best_model.pth')
    else:
        patience_counter += 1
        
    if patience_counter >= patience:
        print(f"Early stopping at epoch {epoch}")
        break

# Load best model
model.load_state_dict(torch.load('best_model.pth'))
```

---

## Appendix: Code Snippets

### A.1 Complete Training Function

```python
def train_model(model, train_loader, test_loader, epochs=100):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    train_losses = []
    test_losses = []
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            
            pred = model(X)
            loss = loss_fn(pred, y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Evaluation
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for X, y in test_loader:
                X, y = X.to(device), y.to(device)
                pred = model(X)
                loss = loss_fn(pred, y)
                test_loss += loss.item()
        
        test_loss /= len(test_loader)
        test_losses.append(test_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Test Loss: {test_loss:.4f}")
    
    return train_losses, test_losses
```

### A.2 Complete Prediction Function

```python
def predict_future(model, recent_data, steps=30, scaler=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    history = recent_data.copy()
    predictions = []
    
    with torch.no_grad():
        for _ in range(steps):
            tensor = torch.tensor(history, dtype=torch.float32)
            tensor = tensor.reshape(1, -1, 1).to(device)
            
            pred = model(tensor)
            pred_val = pred.cpu().item()
            
            predictions.append(pred_val)
            history = np.roll(history, -1)
            history[-1] = pred_val
    
    # Denormalize if scaler provided
    if scaler is not None:
        predictions = scaler.inverse_transform(
            np.array(predictions).reshape(-1, 1)
        ).flatten()
    
    return predictions
```

---

**Last Updated**: June 2026  
**Version**: 1.0  
**Status**: Production Ready ✓
