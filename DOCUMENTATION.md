# AutoML Trading Strategies Framework - Documentation

## Table of Contents

1. [Overview](#overview)
2. [Asset Classes](#asset-classes)
3. [Neural Architectures](#neural-architectures)
4. [Validation Approaches](#validation-approaches)
5. [Performance Metrics](#performance-metrics)
6. [Automation Levels](#automation-levels)
7. [Usage Guide](#usage-guide)
8. [Examples](#examples)

## Overview

The AutoML Trading Strategies Framework provides a comprehensive, automated approach to developing and optimizing trading strategies across multiple asset classes. The framework is organized by five key dimensions:

1. **Asset Class** - Equities, Crypto, Forex, Commodities, Fixed Income, Derivatives
2. **Neural Architecture** - LSTM, GRU, Transformer, CNN, Hybrid models
3. **Validation Approach** - Walk-forward, K-Fold, Purged K-Fold, Combinatorial CV
4. **Performance Metrics** - Risk-adjusted returns, returns, risk, classification metrics
5. **Automation Degree** - Manual, Semi-automated, Automated HPO, Full AutoML

## Asset Classes

### Equities (Stocks)

**Characteristics:**
- Daily frequency typical
- Fundamental and technical analysis
- Corporate actions (splits, dividends)
- Lower volatility than crypto

**Preferred Architectures:** LSTM, Transformer, Hybrid CNN-LSTM

**Typical Features:**
- Price, volume, market cap
- P/E ratio, earnings yield, book-to-market
- Technical indicators (RSI, MACD, Bollinger Bands)
- Sector rotation signals

### Cryptocurrencies

**Characteristics:**
- 24/7 trading
- High volatility
- On-chain metrics available
- Derivatives data (funding rates, liquidations)

**Preferred Architectures:** Transformer, GRU, Hybrid Attention-LSTM

**Typical Features:**
- Price, volume, volatility
- Order book imbalance, funding rates
- Exchange flows, social sentiment
- Network activity, hash rate

### Foreign Exchange (Forex)

**Characteristics:**
- 24/5 trading
- Macro-economic driven
- High leverage available
- Interest rate differential important

**Preferred Architectures:** LSTM, GRU, Transformer

**Typical Features:**
- Price, spread, volume
- Interest rate differential
- Economic indicators (GDP, inflation, trade balance)
- Central bank policy signals

### Commodities

**Characteristics:**
- Seasonality important
- Supply/demand dynamics
- Weather impact (agriculture)
- Geopolitical risk

**Preferred Architectures:** LSTM, Transformer, CNN

**Typical Features:**
- Price, volume, open interest
- Inventory levels, production data
- Seasonal patterns, weather data
- USD strength, inflation

### Fixed Income (Bonds)

**Characteristics:**
- Interest rate sensitive
- Credit risk considerations
- Yield curve dynamics
- Lower volatility

**Preferred Architectures:** LSTM, Transformer, GRU

**Typical Features:**
- Yield, duration, convexity
- Credit spreads, yield curve slope
- Central bank policy, inflation expectations
- Credit ratings, default probability

### Derivatives (Options/Futures)

**Characteristics:**
- Complex payoffs
- Time decay (options)
- Greeks (delta, gamma, theta, vega)
- Embedded leverage

**Preferred Architectures:** Transformer, LSTM, Hybrid Attention-LSTM

**Typical Features:**
- Underlying price, strike, time to expiry
- Greeks (delta, gamma, theta, vega, rho)
- Implied volatility, skew, term structure
- Put-call ratio, open interest

## Neural Architectures

### LSTM (Long Short-Term Memory)

**Best For:** Time series with long-term dependencies

**Advantages:**
- Handles long-term dependencies well
- Mitigates vanishing gradient problem
- Proven track record in finance

**Disadvantages:**
- Slower than GRU
- Not parallelizable (sequential)
- More parameters than GRU

**Typical Parameters:**
- Hidden size: 64-512
- Num layers: 1-4
- Dropout: 0.1-0.5
- Bidirectional: Optional

### GRU (Gated Recurrent Unit)

**Best For:** High-frequency data, faster training

**Advantages:**
- Faster than LSTM
- Fewer parameters
- Good on shorter sequences
- Easier to train

**Disadvantages:**
- May underperform LSTM on very long sequences
- Less memory control than LSTM

**Typical Parameters:**
- Hidden size: 64-512
- Num layers: 1-3
- Dropout: 0.1-0.4

### Transformer

**Best For:** Pattern recognition, long-range dependencies, multi-asset

**Advantages:**
- Captures long-range dependencies
- Parallelizable training
- Attention mechanism shows focus
- State-of-the-art performance

**Disadvantages:**
- High memory usage
- Requires more data
- Complex to tune
- Slower inference

**Typical Parameters:**
- Hidden size: 128-512
- Num layers: 2-6
- Num heads: 4-16
- Dim feedforward: 256-2048

### CNN (Convolutional Neural Network)

**Best For:** Pattern recognition, seasonality

**Advantages:**
- Fast training and inference
- Excellent for pattern recognition
- Good for seasonal patterns
- Parallelizable

**Disadvantages:**
- Limited sequence modeling
- Fixed receptive field
- May miss long-term dependencies

**Typical Parameters:**
- Num layers: 2-4
- Filters: [32, 64, 128] to [128, 256, 512]
- Kernel sizes: [3, 5, 7]

### Hybrid Architectures

**CNN-LSTM:**
- CNN extracts local features
- LSTM models temporal dependencies
- Best for multi-timeframe analysis

**Attention-LSTM:**
- LSTM with attention mechanism
- Focuses on important time steps
- Better interpretability

## Validation Approaches

### Walk-Forward Validation

**Description:** Sequential train/test splits simulating live trading

**Best For:**
- Strategy backtesting
- Live trading simulation
- All asset classes

**Advantages:**
- Most realistic for deployment
- Prevents lookahead bias
- Simulates actual trading

**Disadvantages:**
- Limited data usage
- High variance
- Fewer splits

### Time Series K-Fold

**Description:** K-Fold respecting temporal order

**Best For:**
- Model selection
- Hyperparameter tuning
- Feature validation

**Advantages:**
- More data usage
- Better variance estimation
- Multiple combinations

**Disadvantages:**
- Some lookahead in distant folds
- Less realistic than walk-forward

### Purged K-Fold

**Description:** K-Fold with purging and embargo to prevent leakage

**Best For:**
- Overlapping labels
- High-frequency trading
- Meta-labeling strategies

**Advantages:**
- Prevents label leakage
- Handles overlapping labels
- Accounts for serial correlation

**Disadvantages:**
- Reduces training data
- More complex
- Requires parameter tuning

**Parameters:**
- `purge_length`: Remove samples whose labels overlap
- `embargo_length`: Remove samples before test set

### Combinatorial Purged CV

**Description:** All combinations of test sets with purging

**Best For:**
- Critical model selection
- Small datasets
- High-stakes deployments

**Advantages:**
- Maximum data utilization
- All combinations tested
- Robust performance estimation

**Disadvantages:**
- Very computationally expensive
- Exponential combinations
- Overkill for simple problems

## Performance Metrics

### Risk-Adjusted Returns

**Sharpe Ratio:** (Return - Risk-Free Rate) / Volatility
- Higher is better
- Typical good value: > 1.0
- Excellent: > 2.0

**Sortino Ratio:** Like Sharpe but only penalizes downside volatility
- Higher is better
- More relevant than Sharpe for asymmetric returns

**Calmar Ratio:** CAGR / Max Drawdown
- Higher is better
- Focuses on drawdown risk

**Information Ratio:** (Portfolio Return - Benchmark) / Tracking Error
- Measures active management skill

### Returns Metrics

**Total Return:** Cumulative return over period

**CAGR:** Compound Annual Growth Rate
- Annualized return

**Alpha:** Excess return vs. benchmark
- Positive is better

**Beta:** Systematic risk vs. benchmark
- <1: Less volatile than market
- >1: More volatile

### Risk Metrics

**Maximum Drawdown:** Largest peak-to-trough decline
- Lower is better
- Typical acceptable: < 20%

**Value at Risk (VaR):** Maximum expected loss at confidence level
- Lower is better
- Common: 95% or 99% confidence

**Conditional VaR (CVaR):** Expected loss beyond VaR
- Expected shortfall
- More conservative than VaR

**Volatility:** Standard deviation of returns
- Lower is better (usually)

### Classification Metrics

**Accuracy:** Percentage of correct predictions

**Precision:** True Positives / (True Positives + False Positives)

**Recall:** True Positives / (True Positives + False Negatives)

**F1 Score:** Harmonic mean of Precision and Recall

**Directional Accuracy:** Percentage of correct direction predictions

## Automation Levels

### Level 0: Manual

**Description:** User controls all settings

**Best For:**
- Experts with domain knowledge
- Specific architecture requirements
- Debugging and analysis

**What's Automated:** Nothing

### Level 1: Semi-Automated

**Description:** Provides suggestions for user approval

**Best For:**
- Users learning AutoML
- Iterative development
- Custom requirements

**What's Automated:**
- Feature suggestions
- Architecture recommendations
- Hyperparameter suggestions

### Level 2: Automated HPO

**Description:** Automated hyperparameter optimization

**Best For:**
- Production deployments
- Performance optimization
- Quick prototyping

**What's Automated:**
- Hyperparameter tuning (Optuna)
- Feature selection
- Ensemble creation

**Typical Settings:**
- 100-200 trials
- Early stopping enabled
- Voting/stacking ensembles

### Level 3: Full AutoML

**Description:** Complete automation including architecture search

**Best For:**
- Maximum performance
- Exploratory analysis
- Competitions

**What's Automated:**
- Architecture selection
- Hyperparameter tuning
- Feature engineering
- Ensemble creation
- Model selection

**Typical Settings:**
- 200+ HPO trials
- 50+ NAS trials
- Stacking ensembles
- 6-hour time limit

## Usage Guide

### Basic Usage

```python
from automl_strategies import AutoMLStrategySelector

# Initialize
selector = AutoMLStrategySelector(
    asset_class='crypto',
    automation_level=3,
    validation_method='walk_forward',
    optimization_metric='sharpe_ratio'
)

# Fit
selector.fit(X_train, y_train)

# Evaluate
metrics = selector.evaluate(X_test, y_test)

# Get configuration
config = selector.get_strategy_config()
```

### Advanced Usage

```python
# Custom automation configuration
from automl_strategies.automation import AutomationLevel, get_automation_config

config = get_automation_config(AutomationLevel.FULL_AUTOML)
config.hpo_trials = 500
config.nas_trials = 100
config.max_time_minutes = 720

# Use specific validation
from automl_strategies.validation import PurgedKFold

validator = PurgedKFold(
    n_splits=5,
    purge_length=10,
    embargo_length=5
)

# Custom metrics
from automl_strategies.metrics import sharpe_ratio, sortino_ratio

sharpe = sharpe_ratio(returns, risk_free_rate=0.02)
sortino = sortino_ratio(returns, risk_free_rate=0.02)
```

## Examples

See the `examples/` directory for:
- `quickstart.py` - Basic usage examples
- `asset_class_comparison.py` - Compare asset classes
- `architecture_comparison.py` - Compare architectures
- `validation_methods.py` - Validation method demonstrations

## Best Practices

1. **Start with recommended architectures** for your asset class
2. **Use walk-forward validation** for final evaluation
3. **Enable purging** for overlapping labels
4. **Monitor multiple metrics**, not just one
5. **Consider transaction costs** in performance calculations
6. **Use appropriate automation level** for your use case
7. **Validate on out-of-sample data**
8. **Document your configuration** for reproducibility

## References

- Advances in Financial Machine Learning by Marcos López de Prado
- Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow
- Deep Learning for Time Series Forecasting
