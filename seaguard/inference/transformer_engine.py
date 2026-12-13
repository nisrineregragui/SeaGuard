import torch

from seaguard.models.transformer import MaritimeMAE
from seaguard.models.features import (
    MASKABLE_FEATURES,
    MASKABLE_INDICES,
    FEATURE_SCHEMA_HASH,
)


class TransformerInferenceEngine:

    def __init__(self, checkpoint_path="models/best_model.pt"):

        self.device = torch.device("cpu")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        if checkpoint["feature_schema_hash"] != FEATURE_SCHEMA_HASH:
            raise ValueError("Feature schema mismatch")

        self.model = MaritimeMAE(
            d_model=128,
            n_heads=8,
            n_layers=4,
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        self.model.eval()

        self.indices = torch.tensor(
            MASKABLE_INDICES,
            dtype=torch.long,
            device=self.device,
        )

        # Separate navigation and weather features
        self.weather_features = [
            "wind_speed",
            "visibility",
            "headwind_component",
        ]

        self.navigation_indices = [
            i for i, name in enumerate(MASKABLE_FEATURES)
            if name not in self.weather_features
        ]

        self.weather_indices = [
            i for i, name in enumerate(MASKABLE_FEATURES)
            if name in self.weather_features
        ]

    @torch.inference_mode()
    def predict(self, features):

        x = features.to(self.device).float()

        if x.ndim == 2:
            x = x.unsqueeze(0)

        if x.ndim != 3 or x.shape[1:] != (60, 41):
            raise ValueError("Expected shape: [batch, 60, 41]")

        if not torch.isfinite(x).all():
            raise ValueError("Input contains NaN or Inf")

        # Preserve extreme-value information before clipping
        extreme_mask = x.abs() > 50.0

        # Match the Transformer internal clipping
        model_input = torch.clamp(
            x,
            min=-50.0,
            max=50.0,
        )

        # Model inference
        reconstructed, embedding, _ = self.model(model_input)

        # Select consistent reconstruction targets
        actual = model_input.index_select(
            -1, self.indices
        )

        predicted = reconstructed.index_select(
            -1, self.indices
        )

        # Reconstruction errors
        errors = (actual - predicted) ** 2

        feature_mse = errors.mean(dim=1)

        # Global anomaly scores
        anomaly_scores = torch.linalg.vector_norm(
            feature_mse,
            ord=2,
            dim=-1,
        )

        observation_scores = errors.mean(dim=-1)

        # Navigation anomaly scores
        navigation_scores = torch.linalg.vector_norm(
            feature_mse[:, self.navigation_indices],
            ord=2,
            dim=-1,
        )

        # Weather anomaly scores
        weather_scores = torch.linalg.vector_norm(
            feature_mse[:, self.weather_indices],
            ord=2,
            dim=-1,
        )

        # Navigation score per observation
        navigation_observation_scores = (
            errors[:, :, self.navigation_indices].mean(dim=-1)
        )

        # Build inference results
        results = []

        for i in range(x.shape[0]):

            contributions = {
                name: float(feature_mse[i, j])
                for j, name in enumerate(MASKABLE_FEATURES)
            }

            contributions = dict(
                sorted(
                    contributions.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
            )

            results.append({
                "anomaly_score":
                    anomaly_scores[i].item(),

                "navigation_score":
                    navigation_scores[i].item(),

                "weather_score":
                    weather_scores[i].item(),

                "observation_scores":
                    observation_scores[i].cpu().numpy(),

                "navigation_observation_scores":
                    navigation_observation_scores[i].cpu().numpy(),

                "feature_errors":
                    contributions,

                "embedding":
                    embedding[i].cpu().numpy(),

                "reconstruction":
                    reconstructed[i].cpu().numpy(),

                "extreme_value_count":
                    int(extreme_mask[i].sum().item()),

                "extreme_value_ratio":
                    extreme_mask[i].float().mean().item(),

                "extreme_observation_mask":
                    extreme_mask[i].any(dim=-1).cpu().numpy(),
            })

        return results