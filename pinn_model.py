import numpy as np
import torch

from config import PARAM_NAMES
from training import PINNPowerN


def load_pinn_model(model_file, device):
    checkpoint = torch.load(
        str(model_file), map_location=device, weights_only=False)
    model = PINNPowerN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    scalers = {k: np.asarray(v) for k, v in checkpoint["scalers"].items()}
    return model, scalers


def predict_pinn(model, scalers, params, t_array, device):
    p_phys = np.array([params[k] for k in PARAM_NAMES], dtype=np.float32)
    p_norm = (p_phys - scalers["p_mean"]) / scalers["p_std"]

    t_phys = np.asarray(t_array, dtype=np.float32)
    t_norm = (t_phys - scalers["t_mean"][0]) / scalers["t_std"][0]

    p_tensor = torch.tensor(
        p_norm, dtype=torch.float32, device=device).unsqueeze(0)
    t_tensor = torch.tensor(
        t_norm, dtype=torch.float32, device=device).unsqueeze(0)

    with torch.no_grad():
        pred_norm = model(t_tensor, p_tensor).squeeze(0).cpu().numpy()

    pred = pred_norm * scalers["y_std"] + scalers["y_mean"]
    return pred[:, 0], pred[:, 1]