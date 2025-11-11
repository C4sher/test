"""Base classes for asset class configurations."""

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class AssetClass(str, Enum):
    """Supported asset classes."""

    EQUITIES = "equities"
    CRYPTO = "crypto"
    FOREX = "forex"
    COMMODITIES = "commodities"
    FIXED_INCOME = "fixed_income"
    DERIVATIVES = "derivatives"


class AssetClassConfig(BaseModel):
    """Base configuration for an asset class."""

    name: AssetClass
    description: str
    typical_features: List[str] = Field(default_factory=list)
    preferred_architectures: List[str] = Field(default_factory=list)
    data_frequency: str = "1h"  # Default frequency
    lookback_period: int = 60  # Default lookback in periods
    volatility_adjusted: bool = True
    transaction_costs: float = 0.001  # 10 bps default
    min_samples: int = 1000
    metadata: Dict = Field(default_factory=dict)

    class Config:
        use_enum_values = True


class AssetClassStrategy(BaseModel):
    """Strategy parameters specific to an asset class."""

    asset_class: AssetClass
    feature_engineering: Dict = Field(default_factory=dict)
    preprocessing: Dict = Field(default_factory=dict)
    model_constraints: Dict = Field(default_factory=dict)
    risk_management: Dict = Field(default_factory=dict)

    class Config:
        use_enum_values = True
