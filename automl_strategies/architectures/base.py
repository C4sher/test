"""Base classes for neural network architectures."""

from enum import Enum
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field
import torch.nn as nn


class Architecture(str, Enum):
    """Supported neural network architectures."""

    LSTM = "lstm"
    GRU = "gru"
    TRANSFORMER = "transformer"
    CNN = "cnn"
    HYBRID_CNN_LSTM = "hybrid_cnn_lstm"
    HYBRID_ATTENTION_LSTM = "hybrid_attention_lstm"
    HYBRID_TRANSFORMER_LSTM = "hybrid_transformer_lstm"


class ArchitectureConfig(BaseModel):
    """Base configuration for neural architectures."""

    name: Architecture
    description: str
    input_size: int
    hidden_size: int = 128
    num_layers: int = 2
    output_size: int = 1
    dropout: float = 0.2
    bidirectional: bool = False
    batch_first: bool = True
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)

    # Performance characteristics
    training_speed: str = "medium"  # slow, medium, fast
    inference_speed: str = "medium"
    memory_usage: str = "medium"  # low, medium, high

    # Suitability
    best_for_sequences: bool = True
    best_for_patterns: bool = False
    handles_long_sequences: bool = False
    captures_attention: bool = False

    metadata: Dict = Field(default_factory=dict)

    class Config:
        use_enum_values = True


class BaseNeuralArchitecture(nn.Module):
    """Base class for all neural architectures."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        self.config = config
        self.name = config.name

    def forward(self, x):
        raise NotImplementedError("Subclasses must implement forward()")

    def get_config(self) -> Dict:
        """Get architecture configuration."""
        return self.config.model_dump()

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
