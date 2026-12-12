import numpy as np
import torch

SEED = 42


def set_seeds():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


set_seeds()


def get_device():
    try:
        if torch.cuda.is_available():
            torch.zeros(1, device='cuda')
            print(f'[device] Используется CUDA: {torch.cuda.get_device_name(0)}')
            return torch.device('cuda')
    except Exception as exc:
        print(f'[device] CUDA недоступна, откат на CPU: {exc}')
    print('[device] Используется CPU')
    return torch.device('cpu')


PARAM_NAMES = ["gamma_p", "gamma_e", "mu", "r_fb", "psi_fb"]

PARAM_RANGES = {
    "gamma_p": (3.8, 4.2),
    "gamma_e": (0.025, 0.035),
    "mu":      (1.15, 1.25),
    "r_fb":    (0.02, 0.04),
    "psi_fb":  (0.15 * np.pi, 0.25 * np.pi),
}

P0_DEFAULT = 1e-4
N0_DEFAULT = 1.1

T_SPAN = (0.0, 300.0)
N_POINTS = 1000
SOLVER_METHOD = "RK45"
SOLVER_RTOL = 1e-8
SOLVER_ATOL = 1e-10
SOLVER_MAX_STEP = 0.05

N_SAMPLES = 300
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
VAL_FRACTION = 0.2

PINN_HIDDEN = 128
PINN_DEPTH = 3
PINN_N_OUTPUTS = 2

LAMBDA_DATA = 1.0
LAMBDA_PHYS = 0.1
LAMBDA_IC = 0.1

GRAD_CLIP = 10.0
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 20