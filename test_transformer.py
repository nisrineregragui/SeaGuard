import torch

from seaguard.models.transformer import MaritimeMAE
from seaguard.models.features import FEATURE_SCHEMA_HASH

# Charger le checkpoint
checkpoint = torch.load(
    "models/best_model.pt",
    map_location="cpu",
    weights_only=True,
)

# Vérifier la compatibilité des features
assert checkpoint["feature_schema_hash"] == FEATURE_SCHEMA_HASH
print("Feature schema: OK")

# Initialiser le modèle
model = MaritimeMAE()

# Charger les poids
model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True,
)

model.eval()
print("Pretrained weights: OK")

# Simuler une séquence de 60 observations AIS
features = torch.randn(1, 60, 41)
attention_mask = torch.ones(1, 60, dtype=torch.bool)

# Inférence
with torch.inference_mode():
    reconstruction, embedding, contrastive = model(
        features, attention_mask
    )

print("Reconstruction:", reconstruction.shape)
print("Embedding:", embedding.shape)
print("Contrastive embedding:", contrastive.shape)

assert reconstruction.shape == (1, 60, 41)
assert embedding.shape == (1, 128)
assert contrastive.shape == (1, 64)
assert torch.isfinite(reconstruction).all()

print("TEST PASSED")