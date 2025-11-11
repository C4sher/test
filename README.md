# AutoML Trading Strategies Framework

A comprehensive AutoML-driven framework for trading strategies organized by asset class, neural architecture, validation approach, performance metrics, and degree of automation.

## Project Structure

```
automl_strategies/
├── asset_classes/          # Asset-specific configurations and strategies
├── architectures/          # Neural network architectures
├── validation/            # Validation approaches
├── metrics/               # Performance metrics
├── automation/            # Automation degree controllers
├── strategies/            # Combined strategy implementations
└── utils/                 # Utility functions
```

## Features

### Asset Classes Supported
- **Equities** (Stocks)
- **Cryptocurrencies**
- **Foreign Exchange (Forex)**
- **Commodities**
- **Fixed Income (Bonds)**
- **Derivatives (Options/Futures)**

### Neural Architectures
- **LSTM** (Long Short-Term Memory)
- **GRU** (Gated Recurrent Unit)
- **Transformer** (Attention-based)
- **CNN** (Convolutional Neural Networks)
- **Hybrid Models** (CNN-LSTM, Transformer-LSTM)

### Validation Approaches
- **Walk-Forward** validation
- **K-Fold Cross-Validation**
- **Time Series Split**
- **Purged K-Fold** (for financial time series)
- **Combinatorial Purged CV**

### Performance Metrics
- **Risk-adjusted**: Sharpe Ratio, Sortino Ratio, Calmar Ratio
- **Returns**: Total Return, CAGR, Alpha, Beta
- **Risk**: Max Drawdown, VaR, CVaR
- **Classification**: Accuracy, Precision, Recall, F1-Score

### Automation Degrees
- **Level 0**: Manual configuration
- **Level 1**: Semi-automated with suggestions
- **Level 2**: Automated hyperparameter tuning
- **Level 3**: Full AutoML with architecture search

## Quick Start

```python
from automl_strategies import AutoMLStrategySelector

# Initialize selector
selector = AutoMLStrategySelector(
    asset_class='crypto',
    automation_level=3
)

# Run AutoML
best_strategy = selector.fit(X_train, y_train)

# Evaluate
performance = selector.evaluate(X_test, y_test)
```

## Installation

```bash
pip install -r requirements.txt
```

## License

MIT
