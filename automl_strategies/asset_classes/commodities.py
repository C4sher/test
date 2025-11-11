"""Commodities asset class configuration."""

from .base import AssetClassConfig, AssetClass


class CommoditiesConfig(AssetClassConfig):
    """Configuration for commodities trading strategies."""

    def __init__(self):
        super().__init__(
            name=AssetClass.COMMODITIES,
            description="Physical commodities including energy, metals, and agriculture",
            typical_features=[
                "price",
                "volume",
                "open_interest",
                "inventory_levels",
                "production_data",
                "consumption_trends",
                "weather_data",
                "seasonality",
                "supply_disruptions",
                "geopolitical_risk",
                "usd_strength",
                "inflation",
            ],
            preferred_architectures=[
                "lstm",
                "transformer",
                "cnn",  # Good for seasonal patterns
            ],
            data_frequency="1d",
            lookback_period=252,
            volatility_adjusted=True,
            transaction_costs=0.001,  # 10 bps
            min_samples=2000,
            metadata={
                "market_hours": "varies_by_commodity",
                "trading_days_per_year": 252,
                "typical_holding_period": "days-weeks",
                "seasonality_important": True,
                "supply_demand_driven": True,
                "categories": ["energy", "metals", "agriculture", "livestock"],
            },
        )


def get_commodities_strategy():
    """Get default strategy parameters for commodities."""
    return {
        "feature_engineering": {
            "technical_indicators": ["rsi", "macd", "bollinger", "momentum"],
            "fundamental_data": [
                "inventory_levels",
                "production",
                "consumption",
                "rig_count",  # for oil
            ],
            "seasonal_patterns": ["seasonal_decomposition", "cyclical_features"],
            "macro_features": ["usd_index", "inflation", "interest_rates"],
            "weather_data": ["temperature", "precipitation"],  # for agriculture
        },
        "preprocessing": {
            "normalize": "robust_scaler",
            "handle_missing": "seasonal_interpolate",
            "outlier_detection": "iqr",
            "feature_selection": "lasso",
            "seasonality_adjustment": True,
        },
        "model_constraints": {
            "max_positions": 5,
            "position_size_method": "volatility_parity",
            "rebalance_frequency": "weekly",
            "consider_contango": True,
            "roll_optimization": True,
        },
        "risk_management": {
            "max_drawdown": 0.25,
            "max_leverage": 2.0,
            "stop_loss": 0.08,
            "take_profit": 0.20,
            "var_limit": 0.04,
            "geopolitical_adjustment": True,
        },
    }
