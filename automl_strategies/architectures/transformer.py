"""Transformer architecture with attention mechanism."""

import torch
import torch.nn as nn
import math
from .base import Architecture, ArchitectureConfig, BaseNeuralArchitecture


class TransformerConfig(ArchitectureConfig):
    """Configuration for Transformer architecture."""

    def __init__(self, input_size: int = 10, **kwargs):
        super().__init__(
            name=Architecture.TRANSFORMER,
            description="Transformer with multi-head self-attention mechanism",
            input_size=input_size,
            hidden_size=kwargs.get("hidden_size", 128),
            num_layers=kwargs.get("num_layers", 3),
            output_size=kwargs.get("output_size", 1),
            dropout=kwargs.get("dropout", 0.1),
            batch_first=True,
            training_speed="slow",
            inference_speed="medium",
            memory_usage="high",
            best_for_sequences=True,
            best_for_patterns=True,
            handles_long_sequences=True,
            captures_attention=True,
            hyperparameters={
                "learning_rate": 0.0001,
                "weight_decay": 1e-5,
                "gradient_clip": 1.0,
                "optimizer": "adamw",
                "num_heads": kwargs.get("num_heads", 8),
                "dim_feedforward": kwargs.get("dim_feedforward", 512),
                "warmup_steps": 4000,
            },
            metadata={
                "advantages": [
                    "Captures long-range dependencies",
                    "Parallelizable training",
                    "Attention mechanism shows what model focuses on",
                    "State-of-the-art for many tasks",
                ],
                "disadvantages": [
                    "High memory usage",
                    "Requires more data",
                    "Slower inference than RNNs",
                    "Complex to tune",
                ],
                "typical_use_cases": [
                    "Multi-asset portfolio optimization",
                    "Pattern recognition across markets",
                    "Long-term trend prediction",
                ],
            },
        )


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe)

    def forward(self, x):
        """Add positional encoding to input."""
        x = x + self.pe[: x.size(0)]
        return self.dropout(x)


class TransformerArchitecture(BaseNeuralArchitecture):
    """Transformer neural network implementation."""

    def __init__(self, config: TransformerConfig):
        super().__init__(config)

        # Input embedding
        self.input_projection = nn.Linear(config.input_size, config.hidden_size)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(
            config.hidden_size, dropout=config.dropout
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_size,
            nhead=config.hyperparameters.get("num_heads", 8),
            dim_feedforward=config.hyperparameters.get("dim_feedforward", 512),
            dropout=config.dropout,
            batch_first=config.batch_first,
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=config.num_layers
        )

        # Output layers
        self.fc = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size // 2, config.output_size),
        )

    def forward(self, x, mask=None):
        """
        Forward pass through Transformer.

        Args:
            x: Input tensor of shape (batch, seq_len, input_size)
            mask: Optional attention mask

        Returns:
            Output predictions
        """
        # Project input to hidden dimension
        x = self.input_projection(x)

        # Add positional encoding
        if not self.config.batch_first:
            x = x.transpose(0, 1)  # (seq_len, batch, hidden_size)

        x = self.pos_encoder(x.transpose(0, 1))

        # Transformer encoding
        transformer_out = self.transformer_encoder(x, mask=mask)

        # Use the last token's output
        if self.config.batch_first:
            out = transformer_out.transpose(0, 1)[:, -1, :]
        else:
            out = transformer_out[-1, :, :]

        # Pass through output layers
        predictions = self.fc(out)

        return predictions


def get_transformer_search_space():
    """Get hyperparameter search space for Transformer."""
    return {
        "hidden_size": [128, 256, 512],
        "num_layers": [2, 3, 4, 6],
        "num_heads": [4, 8, 16],
        "dim_feedforward": [256, 512, 1024, 2048],
        "dropout": [0.1, 0.2, 0.3],
        "learning_rate": [1e-5, 5e-5, 1e-4, 5e-4],
        "weight_decay": [1e-6, 1e-5, 1e-4],
        "batch_size": [16, 32, 64, 128],
    }
