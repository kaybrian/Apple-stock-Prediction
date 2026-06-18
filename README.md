# Time Series Stock Price Forecasting with LSTM

A deep learning project that predicts Apple Inc. (AAPL) stock prices using Long Short-Term Memory (LSTM) neural networks. The model is trained on historical stock data from Yahoo Finance and can forecast future price movements.

## 🎯 Project Overview

This project implements a sophisticated time series forecasting system that:
- Downloads historical Apple stock data from Yahoo Finance (1990-present)
- Preprocesses and normalizes the data using MinMaxScaler
- Creates sequences for LSTM training (40-day lookback windows)
- Trains a multi-layer LSTM neural network with dropout regularization
- Generates 30-day forward predictions
- Evaluates model performance using RMSE and R² metrics

## ✨ Features

- **Automated Data Collection**: Downloads real-time AAPL stock data from Yahoo Finance API
- **Advanced Preprocessing**: MinMax normalization for optimal neural network performance
- **Deep LSTM Architecture**: 3-layer LSTM with 128 hidden units and 20% dropout
- **GPU Support**: Automatic detection and utilization of CUDA for faster training
- **Batch Processing**: Efficient training using batched data loading (batch size: 32)
- **Performance Visualization**: Loss curves and price forecasting plots
- **Comprehensive Metrics**: RMSE and R² score evaluation

## 📋 Requirements

### System Requirements
- Python 3.7+
- 4GB+ RAM (8GB+ recommended for optimal performance)
- GPU (NVIDIA CUDA-compatible) for faster training (optional but recommended)

### Python Dependencies
See `requirements.txt` for complete list. Key packages include:
- **PyTorch** (2.2.2): Deep learning framework
- **pandas** (3.0.3): Data manipulation and analysis
- **numpy** (2.4.6): Numerical computing
- **yfinance** (1.4.1): Yahoo Finance API wrapper
- **scikit-learn** (1.9.0): Machine learning utilities
- **matplotlib** (3.11.0) & **seaborn** (0.13.2): Data visualization

## 🚀 Installation

### 1. Clone/Setup the Project
```bash
cd ./timeseries
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Verify Installation
```bash
python -c "import torch; print(f'PyTorch installed: {torch.__version__}')"
python -c "import yfinance; print('yfinance installed')"
```

## 📖 Usage Guide

### Running the Notebook

1. **Launch Jupyter Notebook**:
   ```bash
   jupyter notebook times.ipynb
   ```

2. **Execute Cells in Order**:
   - Cell 1: Import required libraries and configure visualization
   - Cell 2: Download AAPL stock data from Yahoo Finance
   - Cell 3: Visualize historical stock prices
   - Cell 4: Prepare training and test datasets
   - Cell 5: Create LSTM model
   - Cell 6: Train the model
   - Cell 7: Visualize training progress
   - Cell 8: Generate forecasts and evaluate performance

### Key Model Parameters

```python
# Sequence Configuration
sequence_length_train = 40  # Days of history for training sequences
sequence_length_test = 30   # Days of history for test sequences
num_forecast_steps = 30     # Days to forecast into the future

# Model Architecture
input_size = 1              # Single feature: stock price
hidden_size = 128           # LSTM hidden units
num_layers = 3              # Stacked LSTM layers
output_size = 1             # Single prediction: next day price
dropout = 0.2               # Regularization rate

# Training Configuration
batch_size = 32             # Samples per batch
num_epochs = 100            # Training iterations
learning_rate = 0.001       # Adam optimizer learning rate
```

## 📁 Project Structure

```
timeseries/
├── times.ipynb              # Main Jupyter notebook with all code
├── requirements.txt         # Python package dependencies
├── README.md               # Project documentation (this file)
├── ARCHITECTURE.md         # Detailed model architecture documentation
└── TECHNICAL_NOTES.md      # Technical implementation details
```

## 🏗️ Model Architecture

### LSTM Model Design

```
Input Layer (1 feature)
    ↓
LSTM Layer 1 (128 units)
    ↓ (with 20% dropout)
LSTM Layer 2 (128 units)
    ↓ (with 20% dropout)
LSTM Layer 3 (128 units)
    ↓
Fully Connected Layer (1 unit)
    ↓
Output Layer (1 prediction)
```

### Architecture Details

- **Model Type**: Stacked LSTM (3 layers)
- **Dropout**: 20% applied between LSTM layers for regularization
- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam (learning rate: 0.001)
- **Batch Processing**: 32 samples per batch
- **Device**: Automatic GPU/CPU detection

## 📊 Data Flow

```
Raw Stock Data (1990-present)
    ↓
Train/Test Split (80/20)
    ↓
MinMax Normalization (0-1)
    ↓
Sequence Creation (40-day lookback)
    ↓
PyTorch Tensor Conversion
    ↓
LSTM Model Training
    ↓
Evaluation & Forecasting
```

## 📈 Performance Metrics

The model evaluates using two key metrics:

- **RMSE (Root Mean Squared Error)**: Measures average prediction deviation
  - Lower values indicate better predictions
  - Expressed in normalized price units

- **R² Score**: Coefficient of determination
  - Ranges from 0 to 1 (higher is better)
  - Indicates proportion of variance explained by model

### Expected Results

After 100 epochs of training, you should see:
- Converging loss curves (both training and test)
- RMSE typically in range of 0.02-0.08
- R² score typically 0.5-0.9 depending on market volatility

## 🔧 Technical Implementation

### Data Preprocessing
1. Download 35+ years of historical AAPL data
2. Extract 'Open' price as the target variable
3. Normalize to 0-1 range using MinMaxScaler
4. Create overlapping sequences of 40 days
5. Convert to PyTorch tensors for neural network processing

### Training Process
1. Batch the data for efficient GPU utilization
2. Forward pass through LSTM layers
3. Calculate MSE loss
4. Backpropagation and gradient updates
5. Validation on test set every epoch

### Forecasting
1. Use rolling window approach
2. Input last 30 days of known data
3. Generate next-day prediction
4. Roll window and repeat for 30 days
5. Inverse-scale predictions to original price range

## 🚀 Advanced Usage

### Adjusting Hyperparameters

**For better accuracy:**
```python
num_epochs = 200          # More training iterations
hidden_size = 256         # Larger network
num_layers = 4            # More depth
dropout = 0.3             # Stronger regularization
```

**For faster training:**
```python
num_epochs = 50           # Fewer iterations
hidden_size = 64          # Smaller network
batch_size = 64           # Larger batches
learning_rate = 0.01      # Higher learning rate
```

### Using Different Stocks

Modify the stock ticker in the data download cell:
```python
df = yf.download('MSFT', start=start_date, end=end_date)  # Use Microsoft instead
```

### GPU Memory Management

For machines with limited GPU memory:
```python
batch_size = 16           # Reduce batch size
```

## 📚 Dependencies Explanation

| Package | Version | Purpose |
|---------|---------|---------|
| torch | 2.2.2 | Deep learning framework for LSTM implementation |
| pandas | 3.0.3 | Data manipulation and time series handling |
| numpy | 2.4.6 | Numerical computations and array operations |
| scikit-learn | 1.9.0 | Machine learning utilities (metrics, scaling) |
| yfinance | 1.4.1 | Download financial data from Yahoo Finance |
| matplotlib | 3.11.0 | Static plot generation |
| seaborn | 0.13.2 | Statistical data visualization |
| jupyter | 7.x | Interactive notebook environment |
| tqdm | 4.68.3 | Progress bars for training loops |

## 🔮 Future Improvements

1. **Multi-Feature Models**
   - Include High, Low, Close prices
   - Add technical indicators (RSI, MACD, Bollinger Bands)
   - Incorporate trading volume

2. **Advanced Architectures**
   - Bidirectional LSTM (BiLSTM)
   - Attention mechanisms
   - Transformer-based models
   - Ensemble methods

3. **Enhanced Evaluation**
   - Cross-validation for robust metrics
   - Walk-forward validation for realistic backtesting
   - Confidence intervals for predictions

4. **Production Features**
   - Model checkpointing and loading
   - Real-time prediction API
   - Automated retraining pipeline
   - Performance monitoring dashboard

5. **Risk Management**
   - Prediction uncertainty quantification
   - Volatility forecasting
   - Drawdown analysis

## ⚠️ Important Considerations

### Limitations
- **Market Regime Changes**: LSTM may struggle during unprecedented market conditions
- **Data Leakage**: Ensure proper train/test separation
- **Future Data**: Model cannot account for unseen future events
- **Single Feature**: Using only price, not external factors

### Disclaimer
**This model is for educational purposes only.** Stock market predictions are inherently uncertain and should not be used as the sole basis for financial decisions. Always conduct thorough research and consult financial advisors before making investment decisions.

## 🐛 Troubleshooting

### CUDA/GPU Issues
```python
# Force CPU usage if GPU is unavailable
device = torch.device('cpu')
```

### Memory Issues
- Reduce batch_size
- Reduce hidden_size
- Reduce num_epochs
- Process data in smaller chunks

### Data Download Fails
```python
# Retry with extended date range
start_date = '2000-01-01'  # More recent data if older data unavailable
```

## 📝 Notebook Structure

The `times.ipynb` notebook contains:
1. **Library Imports**: All necessary packages and visualization setup
2. **Data Collection**: Yahoo Finance API calls
3. **EDA**: Exploratory data analysis and visualization
4. **Data Preparation**: Scaling, sequencing, and tensor conversion
5. **Model Definition**: LSTM architecture implementation
6. **Training Loop**: Model training with loss tracking
7. **Evaluation**: Performance metrics and visualization
8. **Forecasting**: 30-day forward predictions

## 🤝 Contributing

Feel free to:
- Experiment with different hyperparameters
- Add new features or data sources
- Optimize model architecture
- Improve documentation

## 📄 License

This project is provided as-is for educational purposes.

## 👨‍💻 Author

**Project**: Time Series Stock Price Forecasting with LSTM  
**Date**: 2026

---

## Quick Start Checklist

- [ ] Install dependencies: `pip install -r requirements.txt`
- [ ] Launch Jupyter: `jupyter notebook times.ipynb`
- [ ] Run cells in sequence (1-8)
- [ ] Review loss curves and metrics
- [ ] Experiment with hyperparameters
- [ ] Read documentation files for deeper understanding

## Questions or Issues?

Refer to the technical documentation files:
- `ARCHITECTURE.md`: Detailed model design
- `TECHNICAL_NOTES.md`: Implementation specifics

---

**Last Updated**: June 2026  
**Model Status**: Training Complete ✓  
**Performance**: RMSE tracking and R² evaluation implemented ✓
