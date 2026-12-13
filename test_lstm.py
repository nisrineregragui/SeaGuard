import torch

from seaguard.models.lstm_autoencoder import LSTMAutoencoder

# Initialiser le modèle
model = LSTMAutoencoder()

# Charger les poids préentraînés
checkpoint = torch.load(
    "models/baseline_lstm_ae_best.pt",
    map_location="cpu",
    weights_only=True,
)

model.load_state_dict(checkpoint, strict=True)
model.eval()

print("Pretrained weights: OK")

# Simuler une séquence AIS
features = torch.randn(1, 60, 41)

# Inférence
with torch.inference_mode():
    reconstruction = model(features)

# Vérifier les résultats
print("Input:", features.shape)
print("Reconstruction:", reconstruction.shape)

assert reconstruction.shape == features.shape
assert torch.isfinite(reconstruction).all()

print("TEST PASSED")