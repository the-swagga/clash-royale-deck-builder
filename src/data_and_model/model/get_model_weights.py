import torch, numpy as np

state = torch.load("../../../saved_models/main_model.pkl", map_location="cpu")
weights = {}
for layer, tensor in state.items():
    weights[layer] = (tensor.numpy())

np.savez("../../../saved_models/main_model_weights.npz", **weights)