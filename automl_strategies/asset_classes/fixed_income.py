"""Fixed Income (Bonds) asset class configuration."""

from .base import AssetClassConfig, AssetClass


class FixedIncomeConfig(AssetClassConfig):
    """Configuration for fixed income trading strategies."""

    def __init__(self):
        super().__init__(
            name=AssetClass.FIXED_INCOME,
            description="Government and corporate bonds with interest rate sensitivity",
            typical_features=[
                "price",
                "yield",
                "duration",
                "convexity",
                "credit_spread",
                "yield_curve_slope",
                "central_bank_policy",
                "inflation_expectations",
                "credit_rating",
                "default_probability",
                "liquidity_premium",
                "term_premium",
            ],
            preferred_architectures=[
                "lstm",
                "transformer",
                "gru",
            ],
            data_frequency="1d",
            lookback_period=252,
            volatility_adjusted=True,
            transaction_costs=0.0005,
            min_samples=1500,
            metadata={
                "market_hours": "09:00-17:00",
                "trading_days_per_year": 252,
                "typical_holding_period": "weeks-months",
                "interest_rate_sensitive": True,
                "credit_risk": True,
                "types": ["government", "corporate", "municipal", "convertible"],
            },
        )


def get_fixed_income_strategy():
    """Get default strategy parameters for fixed income."""
    return {
        "feature_engineering": {
            "yield_curve": ["slope", "curvature", "level"],
            "credit_features": ["credit_spread", "cds_spread", "rating_changes"],
            "macro_features": [
                "fed_funds_rate",
                "inflation",
                "unemployment",
                "gdp_growth",
            ],
            "technical_indicators": ["rsi", "moving_averages"],
            "liquidity_metrics": ["bid_ask_spread", "trading_volume"],
        },
        "preprocessing": {
            "normalize": "standard_scaler",
            "handle_missing": "forward_fill",
            "outlier_detection": "mahalanobis",
            "feature_selection": "pca",
        },
        "model_constraints": {
            "max_positions": 10,
            "position_size_method": "duration_matched",
            "rebalance_frequency": "monthly",
            "duration_target": 5.0,
            "credit_limit_per_issuer": 0.10,
        },
        "risk_management": {
            "max_drawdown": 0.10,
            "max_leverage": 1.2,
            "duration_limit": 10.0,
            "credit_rating_floor": "BBB-",
            "var_limit": 0.02,
            "interest_rate_hedge": True,
        },
    }
