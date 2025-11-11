"""Derivatives (Options/Futures) asset class configuration."""

from .base import AssetClassConfig, AssetClass


class DerivativesConfig(AssetClassConfig):
    """Configuration for derivatives trading strategies."""

    def __init__(self):
        super().__init__(
            name=AssetClass.DERIVATIVES,
            description="Options and futures with complex payoff structures",
            typical_features=[
                "underlying_price",
                "strike_price",
                "time_to_expiry",
                "implied_volatility",
                "delta",
                "gamma",
                "theta",
                "vega",
                "rho",
                "open_interest",
                "put_call_ratio",
                "skew",
                "term_structure",
                "basis",
            ],
            preferred_architectures=[
                "transformer",
                "lstm",
                "hybrid_attention_lstm",
            ],
            data_frequency="1h",
            lookback_period=168,  # 1 week for options
            volatility_adjusted=True,
            transaction_costs=0.002,
            min_samples=2000,
            metadata={
                "market_hours": "varies_by_contract",
                "trading_days_per_year": 252,
                "typical_holding_period": "hours-days",
                "time_decay": True,
                "leverage_embedded": True,
                "complex_payoffs": True,
                "types": ["options", "futures", "swaps", "structured"],
            },
        )


def get_derivatives_strategy():
    """Get default strategy parameters for derivatives."""
    return {
        "feature_engineering": {
            "greeks": ["delta", "gamma", "theta", "vega", "rho"],
            "volatility_features": [
                "implied_vol",
                "historical_vol",
                "vol_of_vol",
                "skew",
                "term_structure",
            ],
            "market_structure": [
                "put_call_ratio",
                "max_pain",
                "gamma_exposure",
                "dealer_positioning",
            ],
            "technical_indicators": ["rsi", "macd", "momentum"],
            "underlying_features": ["price", "volume", "trend"],
        },
        "preprocessing": {
            "normalize": "min_max_scaler",
            "handle_missing": "interpolate",
            "outlier_detection": "isolation_forest",
            "feature_selection": "tree_based",
        },
        "model_constraints": {
            "max_positions": 10,
            "position_size_method": "kelly_criterion",
            "rebalance_frequency": "intraday",
            "max_theta_decay": 0.05,
            "delta_neutral": False,
            "expiry_management": "auto_roll",
        },
        "risk_management": {
            "max_drawdown": 0.20,
            "max_leverage": 5.0,  # Embedded leverage
            "max_vega": 1000,
            "max_gamma": 500,
            "var_limit": 0.05,
            "scenario_analysis": True,
            "greeks_monitoring": True,
        },
    }
