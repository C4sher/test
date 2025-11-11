"""Hybrid neural network architectures combining multiple approaches."""

import torch
import torch.nn as nn
from .base import Architecture, ArchitectureConfig, BaseNeuralArchitecture


class HybridCNNLSTMConfig(ArchitectureConfig):
    """Configuration for CNN-LSTM hybrid architecture."""

    def __init__(self, input_size: int = 10, **kwargs):
        super().__init__(
            name=Architecture.HYBRID_CNN_LSTM,
            description="Hybrid CNN-LSTM for pattern recognition and sequence modeling",
            input_size=input_size,
            hidden_size=kwargs.get("hidden_size", 128),
            num_layers=kwargs.get("num_layers", 2),
            output_size=kwargs.get("output_size", 1),
            dropout=kwargs.get("dropout", 0.2),
            batch_first=True,
            training_speed="medium",
            inference_speed="medium",
            memory_usage="medium",
            best_for_sequences=True,
            best_for_patterns=True,
            handles_long_sequences=True,
            captures_attention=False,
            hyperparameters={
                "learning_rate": 0.001,
                "weight_decay": 1e-5,
                "gradient_clip": 1.0,
                "optimizer": "adam",
                "cnn_filters": kwargs.get("cnn_filters", 64),
                "kernel_size": kwargs.get("kernel_size", 3),
            },
            metadata={
                "advantages": [
                    "Combines pattern recognition with sequence modeling",
                    "Extracts local features then models dependencies",
                    "Robust to noise",
                ],
                "disadvantages": [
                    "More complex to tune",
                    "Higher computational cost",
                ],
                "typical_use_cases": [
                    "Multi-timeframe analysis",
                    "Technical pattern trading",
                    "Complex market regimes",
                ],
            },
        )


class HybridCNNLSTMArchitecture(BaseNeuralArchitecture):
    """CNN-LSTM hybrid architecture."""

    def __init__(self, config: HybridCNNLSTMConfig):
        super().__init__(config)

        cnn_filters = config.hyperparameters.get("cnn_filters", 64)
        kernel_size = config.hyperparameters.get("kernel_size", 3)

        # CNN for feature extraction
        self.cnn = nn.Sequential(
            nn.Conv1d(
                in_channels=config.input_size,
                out_channels=cnn_filters,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            nn.BatchNorm1d(cnn_filters),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )

        # LSTM for sequence modeling
        self.lstm = nn.LSTM(
            input_size=cnn_filters,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0,
            batch_first=config.batch_first,
        )

        # Output layers
        self.fc = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size // 2, config.output_size),
        )

    def forward(self, x):
        """Forward pass through CNN-LSTM."""
        batch_size = x.size(0)

        # CNN expects (batch, channels, seq_len)
        x = x.transpose(1, 2)
        x = self.cnn(x)

        # Back to (batch, seq_len, features) for LSTM
        x = x.transpose(1, 2)

        # LSTM
        lstm_out, (hidden, _) = self.lstm(x)

        # Use last hidden state
        out = hidden[-1]

        # Prediction
        predictions = self.fc(out)

        return predictions


class HybridAttentionLSTMArchitecture(BaseNeuralArchitecture):
    """LSTM with attention mechanism."""

    def __init__(self, config: ArchitectureConfig):
        super().__init__(config)

        # LSTM
        self.lstm = nn.LSTM(
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0,
            batch_first=config.batch_first,
        )

        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.Tanh(),
            nn.Linear(config.hidden_size, 1),
        )

        # Output layers
        self.fc = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size // 2, config.output_size),
        )

    def forward(self, x):
        """Forward pass through Attention-LSTM."""
        # LSTM
        lstm_out, _ = self.lstm(x)

        # Calculate attention weights
        attention_weights = self.attention(lstm_out)
        attention_weights = torch.softmax(attention_weights, dim=1)

        # Apply attention
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)

        # Prediction
        predictions = self.fc(context_vector)

        return predictions


class HybridArchitecture:
    """Factory for creating hybrid architectures."""

    @staticmethod
    def create(architecture_type: Architecture, config: ArchitectureConfig):
        """Create a hybrid architecture based on type."""
        if architecture_type == Architecture.HYBRID_CNN_LSTM:
            return HybridCNNLSTMArchitecture(config)
        elif architecture_type == Architecture.HYBRID_ATTENTION_LSTM:
            return HybridAttentionLSTMArchitecture(config)
        else:
            raise ValueError(f"Unknown hybrid architecture: {architecture_type}")


def get_hybrid_search_space(architecture_type: Architecture):
    """Get hyperparameter search space for hybrid architectures."""
    if architecture_type == Architecture.HYBRID_CNN_LSTM:
        return {
            "hidden_size": [64, 128, 256],
            "num_layers": [1, 2, 3],
            "dropout": [0.1, 0.2, 0.3],
            "cnn_filters": [32, 64, 128],
            "kernel_size": [3, 5, 7],
            "learning_rate": [1e-4, 5e-4, 1e-3],
            "batch_size": [32, 64, 128],
        }
    elif architecture_type == Architecture.HYBRID_ATTENTION_LSTM:
        return {
            "hidden_size": [128, 256, 512],
            "num_layers": [2, 3, 4],
            "dropout": [0.1, 0.2, 0.3],
            "learning_rate": [1e-4, 5e-4, 1e-3],
            "batch_size": [32, 64, 128],
        }
    else:
        return {}
