"""Equities (stocks) asset class configuration."""

from .base import AssetClassConfig, AssetClass


class EquitiesConfig(AssetClassConfig):
    """Configuration for equities trading strategies."""

    def __init__(self):
        super().__init__(
            name=AssetClass.EQUITIES,
            description="Stock market equities with fundamental and technical analysis",
            typical_features=[
                "price",
                "volume",
                "market_cap",
                "pe_ratio",
                "rsi",
                "macd",
                "bollinger_bands",
                "moving_averages",
                "earnings_yield",
                "book_to_market",
                "momentum",
                "sector_rotation",
            ],
            preferred_architectures=[
                "lstm",
                "transformer",
                "hybrid_cnn_lstm",
            ],
            data_frequency="1d",  # Daily data typical for stocks
            lookback_period=252,  # 1 year of trading days
            volatility_adjusted=True,
            transaction_costs=0.0005,  # 5 bps for stocks
            min_samples=2520,  # 10 years minimum
            metadata={
                "market_hours": "09:30-16:00 ET",
                "trading_days_per_year": 252,
                "typical_holding_period": "1-30 days",
                "requires_fundamental_data": True,
                "corporate_actions": ["splits", "dividends", "buybacks"],
            },
        )


def get_equities_strategy():
    """Get default strategy parameters for equities."""
    return {
        "feature_engineering": {
            "technical_indicators": ["rsi", "macd", "adx", "bb", "ma_cross"],
            "fundamental_ratios": ["pe", "pb", "roe", "debt_to_equity"],
            "sentiment_features": ["news_sentiment", "social_media"],
            "macro_features": ["vix", "treasury_yield", "sector_performance"],
        },
        "preprocessing": {
            "normalize": "robust_scaler",
            "handle_missing": "forward_fill",
            "outlier_detection": "iqr",
            "feature_selection": "mutual_info",
        },
        "model_constraints": {
            "max_positions": 20,
            "position_size_method": "risk_parity",
            "rebalance_frequency": "weekly",
        },
        "risk_management": {
            "max_drawdown": 0.20,
            "max_leverage": 1.5,
            "stop_loss": 0.05,
            "take_profit": 0.15,
            "var_limit": 0.02,
        },
    }
