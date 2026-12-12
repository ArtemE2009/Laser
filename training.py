from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from scipy.integrate import solve_ivp

from config import (
    SEED, set_seeds, get_device,
    PARAM_NAMES, PARAM_RANGES, P0_DEFAULT, N0_DEFAULT,
    T_SPAN, N_POINTS, SOLVER_METHOD, SOLVER_RTOL, SOLVER_ATOL, SOLVER_MAX_STEP,
    BATCH_SIZE, LEARNING_RATE, VAL_FRACTION,
    PINN_HIDDEN, PINN_DEPTH, PINN_N_OUTPUTS,
    LAMBDA_DATA, LAMBDA_PHYS, LAMBDA_IC,
    GRAD_CLIP, SCHEDULER_FACTOR, SCHEDULER_PATIENCE,
)

set_seeds()


def rhs_powerN(t, y, gamma_p, gamma_e, mu, r_fb, psi_fb):
    P, N = y
    P_eff = max(P, 0.0)
    dP = (gamma_p * (N - 1.0) - 2.0 * r_fb * np.cos(psi_fb)) * P_eff
    dN = -gamma_e * (-mu + N + N * P_eff)
    return [dP, dN]


def solve_powerN(params, t_span=T_SPAN, n_points=N_POINTS):
    y0 = [params.get("P0", P0_DEFAULT), params.get("N0", N0_DEFAULT)]
    t_eval = np.linspace(t_span[0], t_span[1], n_points)
    sol = solve_ivp(
        rhs_powerN, t_span, y0,
        t_eval=t_eval,
        method=SOLVER_METHOD,
        rtol=SOLVER_RTOL, atol=SOLVER_ATOL,
        max_step=SOLVER_MAX_STEP,
        args=(params["gamma_p"], params["gamma_e"], params["mu"],
              params["r_fb"], params["psi_fb"]),
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    y = sol.y.T
    y[:, 0] = np.maximum(y[:, 0], 0.0)
    return sol.t, y


def random_params(rng=None):
    rng = rng or np.random
    p = {name: rng.uniform(lo, hi) for name, (lo, hi) in PARAM_RANGES.items()}
    p["P0"] = P0_DEFAULT
    p["N0"] = N0_DEFAULT
    return p


def generate_dataset(n_samples, dataset_file, progress_cb=None):
    set_seeds()
    dataset_file = Path(dataset_file)
    if dataset_file.exists():
        dataset_file.unlink()
    ok = 0
    with h5py.File(dataset_file, "w") as f:
        for _ in range(n_samples):
            params = random_params()
            try:
                t, y = solve_powerN(params)
            except RuntimeError:
                continue
            grp = f.create_group(f"sample_{ok}")
            grp.create_dataset("params", data=np.array(
                [params[k] for k in PARAM_NAMES], dtype=np.float32))
            grp.create_dataset("t", data=t.astype(np.float32))
            grp.create_dataset("y", data=y.astype(np.float32))
            ok += 1
            if progress_cb is not None:
                progress_cb(ok, n_samples)
    return ok


class PowerNDataset(Dataset):
    def __init__(self, h5_file):
        self.h5_file = Path(h5_file)
        self.params, self.t, self.y = [], [], []
        with h5py.File(self.h5_file, "r") as f:
            keys = sorted(f.keys(), key=lambda s: int(s.split("_")[-1]))
            for key in keys:
                self.params.append(f[key]["params"][:])
                self.t.append(f[key]["t"][:])
                self.y.append(f[key]["y"][:])
        self.params = np.asarray(self.params, dtype=np.float32)
        self.t = np.asarray(self.t, dtype=np.float32)
        self.y = np.asarray(self.y, dtype=np.float32)
        self.p_mean = self.params.mean(axis=0)
        self.p_std = self.params.std(axis=0) + 1e-8
        self.t_mean = self.t.mean()
        self.t_std = self.t.std() + 1e-8
        self.y_mean = self.y.mean(axis=(0, 1))
        self.y_std = self.y.std(axis=(0, 1)) + 1e-8

    def __len__(self):
        return len(self.params)

    def __getitem__(self, idx):
        p_phys = self.params[idx]
        t_phys = self.t[idx]
        y_phys = self.y[idx]
        return (
            torch.tensor((p_phys - self.p_mean) / self.p_std, dtype=torch.float32),
            torch.tensor((t_phys - self.t_mean) / self.t_std, dtype=torch.float32),
            torch.tensor((y_phys - self.y_mean) / self.y_std, dtype=torch.float32),
            torch.tensor(p_phys, dtype=torch.float32),
            torch.tensor(t_phys, dtype=torch.float32),
        )

    def scalers(self):
        return {
            "p_mean": self.p_mean,
            "p_std": self.p_std,
            "t_mean": np.array([self.t_mean], dtype=np.float32),
            "t_std": np.array([self.t_std], dtype=np.float32),
            "y_mean": self.y_mean,
            "y_std": self.y_std,
        }


class PINNPowerN(nn.Module):
    def __init__(self, n_params=len(PARAM_NAMES), hidden=PINN_HIDDEN,
                 depth=PINN_DEPTH, n_outputs=PINN_N_OUTPUTS):
        super().__init__()
        layers = []
        in_dim = 1 + n_params
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(nn.Tanh())
            in_dim = hidden
        layers.append(nn.Linear(in_dim, n_outputs))
        self.net = nn.Sequential(*layers)

    def forward(self, t_norm, p_norm):
        B, Nt = t_norm.shape
        t_in = t_norm.unsqueeze(-1)
        p_in = p_norm.unsqueeze(1).expand(B, Nt, -1)
        return self.net(torch.cat([t_in, p_in], dim=-1))


def rhs_powerN_torch(y_phys, p_phys):
    P = y_phys[..., 0]
    N = y_phys[..., 1]
    gamma_p = p_phys[:, 0].view(-1, 1)
    gamma_e = p_phys[:, 1].view(-1, 1)
    mu = p_phys[:, 2].view(-1, 1)
    r_fb = p_phys[:, 3].view(-1, 1)
    psi_fb = p_phys[:, 4].view(-1, 1)
    dP = (gamma_p * (N - 1.0) - 2.0 * r_fb * torch.cos(psi_fb)) * P
    dN = -gamma_e * (-mu + N + N * P)
    return torch.stack([dP, dN], dim=-1)


def pinn_loss(model, p_norm, t_norm, y_norm, p_phys, scalers_t,
              lambda_data=LAMBDA_DATA, lambda_phys=LAMBDA_PHYS,
              lambda_ic=LAMBDA_IC):
    t_norm = t_norm.clone().detach().requires_grad_(True)
    pred_norm = model(t_norm, p_norm)

    data_loss = torch.mean((pred_norm - y_norm) ** 2)

    dy_dt_norm = torch.zeros_like(pred_norm)
    for j in range(2):
        dy_dt_norm[..., j] = torch.autograd.grad(
            pred_norm[..., j].sum(), t_norm,
            create_graph=True, retain_graph=True,
        )[0]

    y_mean = scalers_t["y_mean"].view(1, 1, 2)
    y_std = scalers_t["y_std"].view(1, 1, 2)
    t_std = scalers_t["t_std"].view(1, 1, 1)

    pred_phys = pred_norm * y_std + y_mean
    dy_dt_phys = dy_dt_norm * y_std / t_std

    rhs = rhs_powerN_torch(pred_phys, p_phys)
    phys_loss = torch.mean((dy_dt_phys - rhs) ** 2)
    ic_loss = torch.mean((pred_norm[:, 0, :] - y_norm[:, 0, :]) ** 2)

    total = lambda_data * data_loss + lambda_phys * phys_loss + lambda_ic * ic_loss
    return total, {"data": data_loss.item(),
                   "phys": phys_loss.item(),
                   "ic": ic_loss.item()}


def train_pinn(dataset_file, model_file, epochs,
               batch_size=BATCH_SIZE, lr=LEARNING_RATE,
               progress_cb=None, device=None):
    if device is None:
        device = get_device()
    else:
        print(f'[train] Устройство: {device}')

    set_seeds()

    ds = PowerNDataset(dataset_file)
    n_val = max(1, int(VAL_FRACTION * len(ds)))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(
        ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    scalers_t = {k: torch.tensor(v, dtype=torch.float32, device=device)
                 for k, v in ds.scalers().items()}

    model = PINNPowerN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=SCHEDULER_FACTOR, patience=SCHEDULER_PATIENCE)

    history = {"train": [], "val": [], "phys": [], "ic": []}

    for epoch in range(epochs):
        model.train()
        train_losses, phys_losses, ic_losses = [], [], []
        for p_norm, t_norm, y_norm, p_phys, _ in train_loader:
            p_norm = p_norm.to(device)
            t_norm = t_norm.to(device)
            y_norm = y_norm.to(device)
            p_phys = p_phys.to(device)
            loss, parts = pinn_loss(model, p_norm, t_norm, y_norm, p_phys, scalers_t)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            train_losses.append(loss.item())
            phys_losses.append(parts["phys"])
            ic_losses.append(parts["ic"])

        model.eval()
        val_losses = []
        with torch.no_grad():
            for p_norm, t_norm, y_norm, _, _ in val_loader:
                p_norm = p_norm.to(device)
                t_norm = t_norm.to(device)
                y_norm = y_norm.to(device)
                pred = model(t_norm, p_norm)
                val_losses.append(torch.mean((pred - y_norm) ** 2).item())

        avg_train = float(np.mean(train_losses))
        avg_val = float(np.mean(val_losses))
        history["train"].append(avg_train)
        history["val"].append(avg_val)
        history["phys"].append(float(np.mean(phys_losses)))
        history["ic"].append(float(np.mean(ic_losses)))

        scheduler.step(avg_val)

        if progress_cb is not None:
            progress_cb(epoch + 1, epochs, {
                "train": avg_train, "val": avg_val,
                "phys": history["phys"][-1], "ic": history["ic"][-1],
            })

    torch.save({
        "model_state_dict": model.state_dict(),
        "scalers": ds.scalers(),
        "param_names": PARAM_NAMES,
        "history": history,
    }, str(model_file))
    return history