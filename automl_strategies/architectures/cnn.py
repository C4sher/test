"""CNN (Convolutional Neural Network) architecture."""

import torch
import torch.nn as nn
from .base import Architecture, ArchitectureConfig, BaseNeuralArchitecture


class CNNConfig(ArchitectureConfig):
    """Configuration for CNN architecture."""

    def __init__(self, input_size: int = 10, **kwargs):
        super().__init__(
            name=Architecture.CNN,
            description="Convolutional Neural Network for pattern recognition",
            input_size=input_size,
            hidden_size=kwargs.get("hidden_size", 128),
            num_layers=kwargs.get("num_layers", 3),
            output_size=kwargs.get("output_size", 1),
            dropout=kwargs.get("dropout", 0.3),
            batch_first=True,
            training_speed="fast",
            inference_speed="fast",
            memory_usage="medium",
            best_for_sequences=False,
            best_for_patterns=True,
            handles_long_sequences=False,
            captures_attention=False,
            hyperparameters={
                "learning_rate": 0.001,
                "weight_decay": 1e-5,
                "gradient_clip": 1.0,
                "optimizer": "adam",
                "kernel_sizes": kwargs.get("kernel_sizes", [3, 5, 7]),
                "num_filters": kwargs.get("num_filters", [64, 128, 256]),
                "pool_size": kwargs.get("pool_size", 2),
            },
            metadata={
                "advantages": [
                    "Fast training and inference",
                    "Excellent for pattern recognition",
                    "Good for seasonality detection",
                    "Parallelizable",
                ],
                "disadvantages": [
                    "Limited sequence modeling",
                    "Fixed receptive field",
                    "May miss long-term dependencies",
                ],
                "typical_use_cases": [
                    "Candlestick pattern recognition",
                    "Seasonal commodities trading",
                    "Technical indicator patterns",
                ],
            },
        )


class CNNArchitecture(BaseNeuralArchitecture):
    """CNN neural network implementation."""

    def __init__(self, config: CNNConfig):
        super().__init__(config)

        kernel_sizes = config.hyperparameters.get("kernel_sizes", [3, 5, 7])
        num_filters = config.hyperparameters.get("num_filters", [64, 128, 256])

        # Ensure we have filters for each layer
        if len(num_filters) < config.num_layers:
            num_filters = num_filters + [num_filters[-1]] * (
                config.num_layers - len(num_filters)
            )

        # Conv layers
        self.conv_layers = nn.ModuleList()
        in_channels = 1  # Treat features as channels

        for i in range(config.num_layers):
            kernel_size = kernel_sizes[i] if i < len(kernel_sizes) else kernel_sizes[-1]
            out_channels = num_filters[i]

            conv_block = nn.Sequential(
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                ),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
                nn.Dropout(config.dropout),
            )

            self.conv_layers.append(conv_block)
            in_channels = out_channels

        # Calculate output size after convolutions
        self.flatten_size = num_filters[-1]

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_size, config.hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, config.output_size),
        )

    def forward(self, x):
        """
        Forward pass through CNN.

        Args:
            x: Input tensor of shape (batch, seq_len, input_size)

        Returns:
            Output predictions
        """
        # Reshape for CNN: (batch, channels, seq_len)
        # Treat the sequence as 1D signal with multiple channels
        batch_size = x.size(0)
        seq_len = x.size(1)
        features = x.size(2)

        # Transpose to (batch, features, seq_len)
        x = x.transpose(1, 2)

        # Reshape to (batch, 1, seq_len * features) for 1D conv
        x = x.reshape(batch_size, 1, -1)

        # Apply convolutional layers
        for conv in self.conv_layers:
            x = conv(x)

        # Global average pooling
        x = torch.mean(x, dim=2, keepdim=True)

        # Pass through fully connected layers
        predictions = self.fc(x)

        return predictions


def get_cnn_search_space():
    """Get hyperparameter search space for CNN."""
    return {
        "num_layers": [2, 3, 4],
        "num_filters": [[32, 64, 128], [64, 128, 256], [128, 256, 512]],
        "kernel_sizes": [[3, 5, 7], [5, 7, 9], [3, 3, 3], [5, 5, 5]],
        "hidden_size": [64, 128, 256],
        "dropout": [0.2, 0.3, 0.4],
        "learning_rate": [1e-4, 5e-4, 1e-3],
        "weight_decay": [1e-6, 1e-5, 1e-4],
        "batch_size": [32, 64, 128],
    }
