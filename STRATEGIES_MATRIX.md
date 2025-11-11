# AutoML Strategies - Organized Matrix

This document provides a comprehensive organization of AutoML-driven strategies by:
1. Asset Class
2. Neural Architecture
3. Validation Approach
4. Performance Metrics
5. Degree of Automation

## 1. Strategies by Asset Class

### Equities (Stocks)

| Architecture | Validation Method | Automation Level | Primary Metric | Use Case |
|--------------|-------------------|------------------|----------------|----------|
| LSTM | Walk-Forward | Level 2-3 | Sharpe Ratio | Long-term trend following |
| Transformer | Purged K-Fold | Level 3 | Information Ratio | Multi-stock portfolio |
| Hybrid CNN-LSTM | Time Series K-Fold | Level 2 | Sortino Ratio | Pattern-based trading |
| GRU | Walk-Forward | Level 1-2 | CAGR | Medium-term momentum |

**Key Features:** P/E ratio, earnings yield, sector rotation, technical indicators
**Transaction Costs:** ~5 bps
**Data Frequency:** Daily
**Risk Management:** Max drawdown 20%, volatility targeting

### Cryptocurrencies

| Architecture | Validation Method | Automation Level | Primary Metric | Use Case |
|--------------|-------------------|------------------|----------------|----------|
| Transformer | Purged K-Fold | Level 3 | Sharpe Ratio | Multi-timeframe analysis |
| GRU | Walk-Forward | Level 2-3 | Calmar Ratio | High-frequency trading |
| Hybrid Attention-LSTM | Combinatorial CV | Level 3 | Sortino Ratio | Volatility arbitrage |
| LSTM | Walk-Forward | Level 2 | Total Return | Trend following |

**Key Features:** Order book imbalance, funding rates, on-chain metrics, social sentiment
**Transaction Costs:** ~20 bps
**Data Frequency:** Hourly
**Risk Management:** Max drawdown 30%, dynamic position sizing

### Foreign Exchange (Forex)

| Architecture | Validation Method | Automation Level | Primary Metric | Use Case |
|--------------|-------------------|------------------|----------------|----------|
| LSTM | Walk-Forward | Level 2 | Sharpe Ratio | Macro trend following |
| GRU | Purged K-Fold | Level 2-3 | Information Ratio | Mean reversion |
| Transformer | Time Series K-Fold | Level 3 | Sortino Ratio | Multi-currency portfolio |
| CNN | Walk-Forward | Level 1-2 | Calmar Ratio | Pattern recognition |

**Key Features:** Interest rate differential, economic indicators, central bank policy
**Transaction Costs:** ~2 pips
**Data Frequency:** 4-hour
**Risk Management:** Max drawdown 15%, correlation limits

### Commodities

| Architecture | Validation Method | Automation Level | Primary Metric | Use Case |
|--------------|-------------------|------------------|----------------|----------|
| LSTM | Walk-Forward | Level 2 | Sharpe Ratio | Seasonal trading |
| Transformer | Purged K-Fold | Level 3 | Calmar Ratio | Multi-commodity portfolio |
| CNN | Time Series K-Fold | Level 2 | Sortino Ratio | Seasonal pattern recognition |
| Hybrid CNN-LSTM | Walk-Forward | Level 2-3 | Total Return | Supply/demand trading |

**Key Features:** Inventory levels, seasonality, weather data, geopolitical risk
**Transaction Costs:** ~10 bps
**Data Frequency:** Daily
**Risk Management:** Max drawdown 25%, geopolitical adjustment

### Fixed Income (Bonds)

| Architecture | Validation Method | Automation Level | Primary Metric | Use Case |
|--------------|-------------------|------------------|----------------|----------|
| LSTM | Walk-Forward | Level 1-2 | Sharpe Ratio | Yield curve trading |
| Transformer | Time Series K-Fold | Level 2-3 | Information Ratio | Credit spread trading |
| GRU | Purged K-Fold | Level 2 | Sortino Ratio | Duration management |
| LSTM | Walk-Forward | Level 1 | Total Return | Buy and hold enhanced |

**Key Features:** Yield curve, credit spreads, central bank policy, inflation
**Transaction Costs:** ~5 bps
**Data Frequency:** Daily
**Risk Management:** Duration limits, credit rating floors

### Derivatives (Options/Futures)

| Architecture | Validation Method | Automation Level | Primary Metric | Use Case |
|--------------|-------------------|------------------|----------------|----------|
| Transformer | Purged K-Fold | Level 3 | Sharpe Ratio | Volatility trading |
| Hybrid Attention-LSTM | Combinatorial CV | Level 3 | Sortino Ratio | Greeks-based strategies |
| LSTM | Walk-Forward | Level 2 | Calmar Ratio | Futures trend following |
| GRU | Purged K-Fold | Level 2-3 | Omega Ratio | Options delta-neutral |

**Key Features:** Greeks, implied volatility, skew, term structure, put-call ratio
**Transaction Costs:** ~20 bps
**Data Frequency:** Hourly/Intraday
**Risk Management:** Greeks limits, scenario analysis

## 2. Strategies by Neural Architecture

### LSTM (Long Short-Term Memory)

**Best Asset Classes:** Equities, Forex, Commodities, Fixed Income

**Recommended Configurations:**

| Asset Class | Hidden Size | Layers | Dropout | Bidirectional | Automation |
|-------------|-------------|--------|---------|---------------|------------|
| Equities | 256 | 2-3 | 0.2 | Yes | Level 2-3 |
| Forex | 128 | 2 | 0.2 | No | Level 2 |
| Commodities | 256 | 3 | 0.3 | Yes | Level 2-3 |
| Fixed Income | 128 | 2 | 0.1 | No | Level 1-2 |

**Validation Methods:** Walk-Forward (primary), Purged K-Fold
**Key Metrics:** Sharpe Ratio, Sortino Ratio, Max Drawdown

### GRU (Gated Recurrent Unit)

**Best Asset Classes:** Crypto, Forex, Derivatives

**Recommended Configurations:**

| Asset Class | Hidden Size | Layers | Dropout | Bidirectional | Automation |
|-------------|-------------|--------|---------|---------------|------------|
| Crypto | 256 | 2 | 0.3 | No | Level 2-3 |
| Forex | 128 | 2 | 0.2 | No | Level 2 |
| Derivatives | 256 | 3 | 0.2 | Yes | Level 2-3 |

**Validation Methods:** Walk-Forward, Purged K-Fold
**Key Metrics:** Sharpe Ratio, Calmar Ratio, Directional Accuracy

### Transformer

**Best Asset Classes:** Crypto, Equities, Commodities, Derivatives

**Recommended Configurations:**

| Asset Class | Hidden Size | Layers | Heads | FFN Dim | Automation |
|-------------|-------------|--------|-------|---------|------------|
| Crypto | 256 | 4 | 8 | 1024 | Level 3 |
| Equities | 256 | 3 | 8 | 512 | Level 3 |
| Commodities | 256 | 4 | 8 | 1024 | Level 3 |
| Derivatives | 512 | 6 | 16 | 2048 | Level 3 |

**Validation Methods:** Purged K-Fold, Combinatorial CV
**Key Metrics:** Sharpe Ratio, Information Ratio, Sortino Ratio

### CNN (Convolutional Neural Network)

**Best Asset Classes:** Commodities, Forex

**Recommended Configurations:**

| Asset Class | Layers | Filters | Kernel Sizes | Automation |
|-------------|--------|---------|--------------|------------|
| Commodities | 3 | [64, 128, 256] | [3, 5, 7] | Level 2 |
| Forex | 3 | [32, 64, 128] | [5, 7, 9] | Level 1-2 |

**Validation Methods:** Time Series K-Fold, Walk-Forward
**Key Metrics:** Sortino Ratio, Directional Accuracy

### Hybrid Models

**CNN-LSTM:**
- **Best for:** Multi-timeframe analysis, pattern recognition
- **Asset Classes:** Equities, Commodities
- **Automation:** Level 2-3

**Attention-LSTM:**
- **Best for:** Interpretable strategies, complex dependencies
- **Asset Classes:** Crypto, Derivatives
- **Automation:** Level 3

## 3. Strategies by Validation Approach

### Walk-Forward Validation

**Recommended For:** All asset classes in production

| Asset Class | Train/Test Split | Gap | Use Case |
|-------------|------------------|-----|----------|
| Equities | 80/20 | 1 day | Final evaluation |
| Crypto | 80/20 | 1 hour | Live trading simulation |
| Forex | 80/20 | 4 hours | Real-time deployment |
| Commodities | 80/20 | 1 day | Seasonal strategies |
| Fixed Income | 85/15 | 1 day | Conservative strategies |
| Derivatives | 75/25 | 1 day | High-frequency |

**Automation Levels:** All (0-3)
**Primary Use:** Final strategy evaluation, deployment readiness

### Time Series K-Fold

**Recommended For:** Model selection, hyperparameter tuning

| Asset Class | Splits | Use Case |
|-------------|--------|----------|
| Equities | 5 | Architecture comparison |
| Crypto | 5-10 | Feature engineering |
| Forex | 5 | Hyperparameter tuning |
| Commodities | 5 | Seasonal parameter tuning |

**Automation Levels:** Level 2-3
**Primary Use:** Development, optimization

### Purged K-Fold

**Recommended For:** Strategies with overlapping labels

| Asset Class | Splits | Purge | Embargo | Use Case |
|-------------|--------|-------|---------|----------|
| Crypto | 5 | 10 periods | 5 periods | High-frequency |
| Derivatives | 5 | 10 periods | 5 periods | Options strategies |
| Equities | 5 | 5 periods | 3 periods | Meta-labeling |

**Automation Levels:** Level 2-3
**Primary Use:** Prevent label leakage, overlapping positions

### Combinatorial Purged CV

**Recommended For:** Critical decisions, small datasets

| Asset Class | Splits | Test Groups | Use Case |
|-------------|--------|-------------|----------|
| Fixed Income | 4 | 2 | Credit strategies |
| Derivatives | 4 | 2 | Complex options |
| Equities | 5 | 2 | High-stakes portfolios |

**Automation Levels:** Level 3
**Primary Use:** Maximum robustness, competitions

## 4. Strategies by Performance Metrics

### Sharpe Ratio (Primary)

**Optimization Target:** Risk-adjusted returns

| Asset Class | Target Value | Architecture | Validation |
|-------------|--------------|--------------|------------|
| Equities | > 1.5 | LSTM, Transformer | Walk-Forward |
| Crypto | > 2.0 | Transformer, GRU | Purged K-Fold |
| Forex | > 1.2 | LSTM, GRU | Walk-Forward |
| Commodities | > 1.3 | LSTM, CNN | Walk-Forward |
| Fixed Income | > 1.0 | LSTM | Walk-Forward |
| Derivatives | > 1.8 | Transformer | Purged K-Fold |

### Sortino Ratio (Downside Focus)

**Optimization Target:** Minimize downside risk

| Asset Class | Target Value | Best Architecture |
|-------------|--------------|-------------------|
| Crypto | > 2.5 | Hybrid Attention-LSTM |
| Equities | > 2.0 | Hybrid CNN-LSTM |
| Forex | > 1.5 | Transformer |

### Calmar Ratio (Drawdown Focus)

**Optimization Target:** Return / Max Drawdown

| Asset Class | Target Value | Best Architecture |
|-------------|--------------|-------------------|
| Crypto | > 3.0 | GRU |
| Commodities | > 2.0 | Hybrid CNN-LSTM |
| Derivatives | > 2.5 | LSTM |

### Information Ratio (Active Management)

**Optimization Target:** Outperform benchmark

| Asset Class | Target Value | Best Architecture |
|-------------|--------------|-------------------|
| Equities | > 0.5 | Transformer |
| Fixed Income | > 0.4 | GRU |
| Forex | > 0.3 | Transformer |

## 5. Strategies by Automation Degree

### Level 0: Manual Configuration

**User Control:** Full
**Recommended For:** Experts, specific requirements

| Component | User Configures |
|-----------|----------------|
| Architecture | ✓ Manual selection |
| Hyperparameters | ✓ Manual tuning |
| Features | ✓ Manual selection |
| Validation | ✓ Manual choice |
| Ensemble | ✗ Not used |

**Best Use Cases:**
- Research and analysis
- Debugging specific strategies
- Domain expert implementation
- Regulatory compliance needs

### Level 1: Semi-Automated

**User Control:** High
**Recommended For:** Learning, iterative development

| Component | Automation |
|-----------|------------|
| Architecture | Suggestions provided |
| Hyperparameters | Suggestions provided |
| Features | Auto-suggested, user approves |
| Validation | User selects |
| Ensemble | Optional |

**Best Use Cases:**
- Educational purposes
- Custom strategy development
- Hybrid approaches
- Explainable AI requirements

### Level 2: Automated HPO

**User Control:** Medium
**Recommended For:** Production, optimization

| Component | Automation |
|-----------|------------|
| Architecture | User selects or recommended |
| Hyperparameters | ✓ Fully automated (Optuna) |
| Features | ✓ Automated selection |
| Validation | User selects |
| Ensemble | ✓ Voting/Stacking (3-5 models) |

**Configuration:**
- 100-200 HPO trials
- Early stopping enabled
- Parallel execution
- Time limit: 1-3 hours

**Best Use Cases:**
- Production deployments
- Performance optimization
- Quick prototyping
- Standard strategies

### Level 3: Full AutoML

**User Control:** Minimal
**Recommended For:** Maximum performance, exploration

| Component | Automation |
|-----------|------------|
| Architecture | ✓ NAS (50+ trials) |
| Hyperparameters | ✓ Extensive HPO (200+ trials) |
| Features | ✓ Advanced feature engineering |
| Validation | ✓ Optimal method selection |
| Ensemble | ✓ Stacking (5+ models) |

**Configuration:**
- 200+ HPO trials
- 50+ NAS trials
- Stacking ensembles
- Time limit: 6+ hours
- GPU acceleration recommended

**Best Use Cases:**
- Competitions (Kaggle-style)
- Maximum performance required
- Exploratory analysis
- Resource-rich environments

## Strategy Selection Decision Tree

```
1. Select Asset Class
   └─> Determines: Preferred architectures, features, costs

2. Select Automation Level (based on resources/expertise)
   ├─> Level 0: Expert with specific requirements
   ├─> Level 1: Learning or custom development
   ├─> Level 2: Production with good performance
   └─> Level 3: Maximum performance, have resources

3. Select Architecture (or let AutoML decide)
   ├─> LSTM: General-purpose, proven
   ├─> GRU: Faster, high-frequency
   ├─> Transformer: Maximum performance, resources available
   ├─> CNN: Pattern recognition, seasonality
   └─> Hybrid: Complex strategies, multiple timeframes

4. Select Validation Method
   ├─> Walk-Forward: Final evaluation, deployment
   ├─> Time Series K-Fold: Development, optimization
   ├─> Purged K-Fold: Overlapping labels
   └─> Combinatorial CV: Maximum robustness

5. Select Primary Metric
   ├─> Sharpe Ratio: General risk-adjusted
   ├─> Sortino Ratio: Downside risk focus
   ├─> Calmar Ratio: Drawdown averse
   └─> Information Ratio: Beat benchmark
```

## Recommended Combinations

### Conservative Portfolio (Low Risk)

- **Asset Class:** Fixed Income, Equities
- **Architecture:** LSTM (bidirectional)
- **Validation:** Walk-Forward with embargo
- **Metric:** Sortino Ratio
- **Automation:** Level 1-2
- **Target:** Sharpe > 1.0, Max DD < 10%

### Aggressive Growth (High Risk)

- **Asset Class:** Crypto, Derivatives
- **Architecture:** Transformer
- **Validation:** Purged K-Fold
- **Metric:** Calmar Ratio
- **Automation:** Level 3
- **Target:** Sharpe > 2.0, Max DD < 30%

### Balanced Multi-Asset

- **Asset Class:** Equities, Forex, Commodities
- **Architecture:** Hybrid CNN-LSTM
- **Validation:** Combinatorial Purged CV
- **Metric:** Sharpe Ratio
- **Automation:** Level 2-3
- **Target:** Sharpe > 1.5, Max DD < 20%

### High-Frequency Trading

- **Asset Class:** Crypto, Forex
- **Architecture:** GRU
- **Validation:** Purged K-Fold
- **Metric:** Directional Accuracy
- **Automation:** Level 2
- **Target:** Accuracy > 55%, Sharpe > 2.0
