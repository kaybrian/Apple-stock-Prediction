# Quick Start Guide

Get your LSTM time series forecasting model running in 5 minutes!

## 🚀 Installation (2 minutes)

```bash
# 1. Navigate to project directory
cd ./timeseries

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify installation
python -c "import torch; import yfinance; print('✓ Ready to go!')"
```

## ▶️ Run the Model (3 minutes)

### Option 1: Jupyter Notebook (Recommended)
```bash
# Launch notebook
jupyter notebook times.ipynb

# Run cells in order (1-9):
# 1. Import libraries
# 2. Download data
# 3. Plot data
# 4. Prepare data
# 5. Create sequences
# 6. Define model
# 7. Train (takes 5-10 minutes)
# 8. Plot results
# 9. Evaluate metrics
```

### Option 2: Command Line
```bash
# Run Python script (if wrapped)
python train_model.py
```

## 📊 Expected Output

After running all cells, you should see:

```
✓ Data downloaded: ~9000 days of AAPL prices
✓ Train/Test split: 7200 / 1800 sequences
✓ Model created: 330K parameters
✓ Training complete: 100 epochs
✓ RMSE: 0.02-0.08 (normalized scale)
✓ R² Score: 0.5-0.9 (depending on volatility)
✓ 30-day forecast generated
```

## 🎯 Key Results to Look For

### 1. Loss Curve
- Both training and test loss should **decrease over time**
- Gap between curves should remain **stable** (not diverging)
- Convergence typically around **epoch 50-80**

### 2. Prediction Accuracy
- **RMSE < 0.05**: Excellent predictions
- **0.05 < RMSE < 0.10**: Good predictions  
- **RMSE > 0.10**: Model needs tuning

### 3. R² Score
- **R² > 0.7**: Model captures trend well
- **0.5 < R² < 0.7**: Moderate performance
- **R² < 0.5**: Model needs improvement

## 🔧 Quick Adjustments

### Faster Training (35 epochs)
```python
# In training cell:
num_epochs = 35  # Instead of 100
batch_size = 64  # Instead of 32
```

### Better Accuracy (longer training)
```python
num_epochs = 150  # More iterations
hidden_size = 256  # Larger network
num_layers = 4     # More depth
```

### Reduce Memory Usage
```python
batch_size = 16   # Smaller batches
hidden_size = 64  # Smaller network
sequence_length = 30  # Shorter sequences
```

## 📁 Project Structure

```
timeseries/
├── times.ipynb              ← Run this!
├── requirements.txt         ← Dependencies
├── README.md               ← Full documentation
├── ARCHITECTURE.md         ← Model details
├── TECHNICAL_NOTES.md      ← Implementation guide
└── QUICKSTART.md          ← You are here
```

## ❓ Troubleshooting

### Problem: "Module not found" error
```bash
# Solution: Reinstall dependencies
pip install --upgrade -r requirements.txt
```

### Problem: CUDA error (GPU issues)
```python
# Solution: In notebook, modify device line
device = torch.device('cpu')  # Force CPU
```

### Problem: Data download fails
```python
# Solution: Try with different date range
start_date = '2015-01-01'  # More recent data
```

### Problem: Model training too slow
```python
# Solution: Reduce epochs and batch size
num_epochs = 20
batch_size = 64
```

## 📊 Understanding Results

### What the metrics mean:

| Metric | Good | Bad | Why |
|--------|------|-----|-----|
| RMSE | < 0.05 | > 0.15 | Prediction error size |
| R² | > 0.7 | < 0.3 | Model fit quality |
| Training Loss | ↓ | ↑ | Model learning |
| Test Loss | ↓ | ↑ | Generalization |

## 🎓 Next Steps

1. **Understand the code**: Read ARCHITECTURE.md
2. **Try modifications**: Adjust hyperparameters
3. **Experiment**: Use different stocks (MSFT, GOOGL, TSLA)
4. **Deploy**: Use TECHNICAL_NOTES.md for production setup

## 📚 Documentation Map

```
QUICKSTART.md (You are here)
    ↓ For more depth
README.md (Full overview)
    ↓ Need technical details?
ARCHITECTURE.md (Model design)
    ↓ Implementation specifics?
TECHNICAL_NOTES.md (Deep dive)
```

## 🎯 Common Tasks

### Change Stock Symbol
```python
# In cell 2, modify:
df = yf.download('MSFT', start=start_date, end=end_date)  # Microsoft
# or
df = yf.download('GOOGL', start=start_date, end=end_date)  # Google
# or
df = yf.download('TSLA', start=start_date, end=end_date)   # Tesla
```

### Forecast More Days
```python
# In prediction cell, modify:
num_forecast_steps = 60  # Instead of 30
```

### Adjust Lookback Window
```python
# For training:
sequence_length = 60  # Instead of 40 (more history)

# For testing:
sequence_length = 45  # Instead of 30
```

## ⏱️ Timeline

| Task | Time |
|------|------|
| Installation | 1 min |
| Download data | 2 min |
| Prepare data | 1 min |
| Run training | 5-10 min |
| Generate predictions | 30 sec |
| **Total** | **~10-15 min** |

## 🚦 Status Indicators

```
✓ Ready to use:
  ├─ All dependencies installed
  ├─ Data downloadable
  ├─ GPU available (optional)
  └─ Notebook executable

⚠ Warnings to watch:
  ├─ High RMSE (adjust parameters)
  ├─ Training loss plateaus (increase learning rate)
  ├─ Memory errors (reduce batch size)
  └─ Diverging loss (reduce learning rate)

✗ Error to fix:
  ├─ ModuleNotFoundError (run pip install)
  ├─ Data download failure (check internet)
  ├─ CUDA errors (force CPU)
  └─ NaN loss (restart notebook, reset random seed)
```

## 💡 Pro Tips

1. **GPU Check**: Look at device output, should be 'cuda' for fast training
2. **Loss Inspection**: Plot loss curves to understand convergence
3. **Early Stopping**: Can stop training when loss plateaus
4. **Random Seed**: Set for reproducible results:
   ```python
   np.random.seed(42)
   torch.manual_seed(42)
   ```
5. **Batch Normalization**: Consider adding for more stable training
6. **Save Model**: After training, save weights:
   ```python
   torch.save(model.state_dict(), 'model.pth')
   ```

## 📞 Support Resources

- **PyTorch Docs**: https://pytorch.org/docs/stable/
- **scikit-learn**: https://scikit-learn.org/
- **yfinance**: https://github.com/ranaroussi/yfinance
- **Jupyter Help**: jupyter.org

---

**That's it! You're ready to run the model.** 

Start with the notebook, watch the loss curves decrease, and see predictions come to life! 🚀

---

**Last Updated**: June 2026  
**Duration**: 5 minutes  
**Difficulty**: Beginner
