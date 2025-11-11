"""Cryptocurrency asset class configuration."""

from .base import AssetClassConfig, AssetClass


class CryptoConfig(AssetClassConfig):
    """Configuration for cryptocurrency trading strategies."""

    def __init__(self):
        super().__init__(
            name=AssetClass.CRYPTO,
            description="Cryptocurrency markets with 24/7 trading and high volatility",
            typical_features=[
                "price",
                "volume",
                "volatility",
                "order_book_imbalance",
                "funding_rate",
                "open_interest",
                "liquidations",
                "exchange_flows",
                "social_sentiment",
                "hash_rate",
                "network_activity",
                "fear_greed_index",
            ],
            preferred_architectures=[
                "transformer",
                "gru",
                "hybrid_attention_lstm",
            ],
            data_frequency="1h",  # Hourly for crypto
            lookback_period=720,  # 30 days
            volatility_adjusted=True,
            transaction_costs=0.002,  # 20 bps typical for crypto
            min_samples=5000,  # More data needed due to volatility
            metadata={
                "market_hours": "24/7",
                "trading_days_per_year": 365,
                "typical_holding_period": "minutes-days",
                "high_volatility": True,
                "market_manipulation_risk": "high",
                "liquidity_varies": True,
            },
        )


def get_crypto_strategy():
    """Get default strategy parameters for cryptocurrencies."""
    return {
        "feature_engineering": {
            "technical_indicators": ["rsi", "macd", "bb", "vwap", "orderbook_imbalance"],
            "onchain_metrics": ["active_addresses", "transaction_volume", "hash_rate"],
            "derivatives_data": ["funding_rate", "open_interest", "liquidations"],
            "sentiment_features": ["twitter_sentiment", "reddit_sentiment", "fear_greed"],
            "cross_exchange": ["arbitrage_spread", "flow_analysis"],
        },
        "preprocessing": {
            "normalize": "robust_scaler",  # Better for outliers
            "handle_missing": "interpolate",
            "outlier_detection": "isolation_forest",
            "feature_selection": "recursive_elimination",
        },
        "model_constraints": {
            "max_positions": 5,
            "position_size_method": "volatility_adjusted",
            "rebalance_frequency": "hourly",
            "max_position_size": 0.20,
        },
        "risk_management": {
            "max_drawdown": 0.30,
            "max_leverage": 3.0,
            "stop_loss": 0.03,
            "take_profit": 0.10,
            "var_limit": 0.05,
            "dynamic_position_sizing": True,
        },
    }
