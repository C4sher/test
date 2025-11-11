"""Foreign Exchange (Forex) asset class configuration."""

from .base import AssetClassConfig, AssetClass


class ForexConfig(AssetClassConfig):
    """Configuration for forex trading strategies."""

    def __init__(self):
        super().__init__(
            name=AssetClass.FOREX,
            description="Foreign exchange pairs with macro-economic drivers",
            typical_features=[
                "price",
                "volume",
                "spread",
                "interest_rate_diff",
                "inflation_diff",
                "gdp_growth",
                "trade_balance",
                "central_bank_policy",
                "economic_calendar",
                "political_stability",
                "currency_correlation",
                "carry_trade_signal",
            ],
            preferred_architectures=[
                "lstm",
                "gru",
                "transformer",
            ],
            data_frequency="4h",  # 4-hour candles typical
            lookback_period=360,  # 60 days
            volatility_adjusted=True,
            transaction_costs=0.0002,  # 2 pips typical spread
            min_samples=3000,
            metadata={
                "market_hours": "24/5",  # Closes on weekends
                "trading_days_per_year": 260,
                "typical_holding_period": "hours-days",
                "leverage_available": "high",
                "macro_driven": True,
                "major_pairs": ["EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF"],
            },
        )


def get_forex_strategy():
    """Get default strategy parameters for forex."""
    return {
        "feature_engineering": {
            "technical_indicators": ["rsi", "macd", "atr", "pivot_points"],
            "macro_features": [
                "interest_rate_differential",
                "inflation_differential",
                "gdp_growth_diff",
                "trade_balance",
            ],
            "sentiment_features": ["cot_report", "positioning"],
            "carry_trade": ["interest_rate_carry", "rollover_cost"],
            "correlation": ["cross_pair_correlation", "risk_sentiment"],
        },
        "preprocessing": {
            "normalize": "standard_scaler",
            "handle_missing": "forward_fill",
            "outlier_detection": "zscore",
            "feature_selection": "pca",
        },
        "model_constraints": {
            "max_positions": 3,  # Focus on few pairs
            "position_size_method": "fixed_fractional",
            "rebalance_frequency": "4h",
            "max_correlation": 0.7,
        },
        "risk_management": {
            "max_drawdown": 0.15,
            "max_leverage": 10.0,  # FX allows high leverage
            "stop_loss": 0.02,
            "take_profit": 0.04,
            "var_limit": 0.03,
            "consider_swaps": True,
        },
    }
