"""GRU (Gated Recurrent Unit) architecture."""

import torch
import torch.nn as nn
from .base import Architecture, ArchitectureConfig, BaseNeuralArchitecture


class GRUConfig(ArchitectureConfig):
    """Configuration for GRU architecture."""

    def __init__(self, input_size: int = 10, **kwargs):
        super().__init__(
            name=Architecture.GRU,
            description="Gated Recurrent Unit network, faster alternative to LSTM",
            input_size=input_size,
            hidden_size=kwargs.get("hidden_size", 128),
            num_layers=kwargs.get("num_layers", 2),
            output_size=kwargs.get("output_size", 1),
            dropout=kwargs.get("dropout", 0.2),
            bidirectional=kwargs.get("bidirectional", False),
            batch_first=True,
            training_speed="fast",
            inference_speed="fast",
            memory_usage="low",
            best_for_sequences=True,
            best_for_patterns=False,
            handles_long_sequences=True,
            captures_attention=False,
            hyperparameters={
                "learning_rate": 0.001,
                "weight_decay": 1e-5,
                "gradient_clip": 1.0,
                "optimizer": "adam",
            },
            metadata={
                "advantages": [
                    "Faster than LSTM",
                    "Fewer parameters than LSTM",
                    "Good performance on shorter sequences",
                    "Easier to train",
                ],
                "disadvantages": [
                    "May underperform LSTM on very long sequences",
                    "Less control over memory",
                ],
                "typical_use_cases": [
                    "Forex trading",
                    "Crypto price prediction",
                    "High-frequency data",
                ],
            },
        )


class GRUArchitecture(BaseNeuralArchitecture):
    """GRU neural network implementation."""

    def __init__(self, config: GRUConfig):
        super().__init__(config)

        self.gru = nn.GRU(
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0,
            bidirectional=config.bidirectional,
            batch_first=config.batch_first,
        )

        # Calculate the size after GRU
        gru_output_size = (
            config.hidden_size * 2 if config.bidirectional else config.hidden_size
        )

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(gru_output_size, gru_output_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(gru_output_size // 2, config.output_size),
        )

    def forward(self, x):
        """
        Forward pass through GRU.

        Args:
            x: Input tensor of shape (batch, seq_len, input_size)

        Returns:
            Output predictions
        """
        # GRU forward pass
        gru_out, hidden = self.gru(x)

        # Use the last hidden state for prediction
        if self.config.bidirectional:
            # Concatenate forward and backward hidden states
            out = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            out = hidden[-1]

        # Pass through fully connected layers
        predictions = self.fc(out)

        return predictions


def get_gru_search_space():
    """Get hyperparameter search space for GRU."""
    return {
        "hidden_size": [64, 128, 256, 512],
        "num_layers": [1, 2, 3],
        "dropout": [0.1, 0.2, 0.3],
        "bidirectional": [True, False],
        "learning_rate": [1e-4, 5e-4, 1e-3, 5e-3],
        "weight_decay": [1e-6, 1e-5, 1e-4],
        "batch_size": [32, 64, 128, 256],
    }
