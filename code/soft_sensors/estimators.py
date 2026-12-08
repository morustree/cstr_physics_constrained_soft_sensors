"""
estimators.py — the six estimators of the study.

  MB   model-based soft sensor (mass balance with nominal parameters, no learning)
  PLS  partial least squares regression on the input windows
  M1   MLP without constraints          M2  MLP with a hard bound on the output
  M3   MLP with a physics penalty       M4  MLP with hard bound + physics penalty

The networks run on the GPU when one is available (Google Colab, T4) and on the CPU otherwise.

A trained network is represented by a "model dictionary" with the keys:
  net (the torch module), std (its Standardiser), kind ("M1"…"M4"), hp (hyperparameters), k0_physics_factor,
  inputs (measured variables used) and, after train_network, rmse_valid, epochs and hist (training history).
"""
from __future__ import annotations

import copy
import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.cross_decomposition import PLSRegression

from cstr_simulation.cstr_parameters import PLANT, SAMPLING_INTERVAL
from cstr_simulation.generate_datasets import LAB_INTERVAL_DEPLOY
from . import data_preparation as D
from .soft_sensor_config import INPUTS, LAB_INTERVAL, MAX_WINDOW, MAX_EPOCHS, EVAL_EVERY, PATIENCE, FINE_TUNE_EPOCHS

Dataset = dict[str, Any]
Model = dict[str, Any]
Hyperparameters = dict[str, Any]

LOGIT_EPS = 1e-6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# kind -> (hard bound on the output, physics penalty in the loss): the 2×2 ablation of the study.
NETWORKS = {"M1": (False, False), "M2": (True, False), "M3": (False, True), "M4": (True, True)}
BASE_KEYS = ("L", "layers", "width", "lr", "wd")   # base configuration shared by M1–M4
_STD_EPSILON = 1e-12                               # avoids division by zero for constant inputs


# ------------------------------------------------------------------ MB: model-based soft sensor
def model_based_sensor(d: Dataset, k0_factor: float = 1.0, reset_at_labels: bool = True,
                       interval: int = LAB_INTERVAL_DEPLOY, method: str = "exact") -> np.ndarray:
    """Estimates C by integrating the mass balance with nominal parameters and the measurements of Ci and T.

    Args:
        d: data dictionary with Ci, T and C (measured C is used only to reset the state at the analyses).
        k0_factor: k0 used by the sensor / nominal k0.
        reset_at_labels: reset the state to the measured C at every laboratory analysis.
        interval: interval between analyses (min), one per day after deployment.
        method: 'exact' (affine map, used in this work), 'euler' (explicit Euler with a 1-min step) or 'qss'
            (quasi-steady state, no dynamics).

    Returns:
        Estimates of C, shaped like d["Ci"]. Since the time constant of C is about 0.15 min, the reset has practically
        no effect on the error (sensitivity_analyses.py, experiment E).
    """
    feed, temperature, measured_concentration = d["Ci"], d["T"], d["C"]
    n_sets, n_instants = feed.shape
    has_analysis = D.label_mask(n_instants, interval)
    k0 = PLANT.k0 * k0_factor
    dilution_rate = PLANT.Q / PLANT.V
    estimate = np.zeros((n_sets, n_instants))
    if method == "qss":
        return dilution_rate * feed / (dilution_rate + k0 * np.exp(-PLANT.E_R / temperature))
    A, B = D.affine_map(feed, temperature, k0=k0)
    # Start from the steady state of the first measured inputs.
    estimate[:, 0] = dilution_rate * feed[:, 0] / (dilution_rate + k0 * np.exp(-PLANT.E_R / temperature[:, 0]))
    state = estimate[:, 0].copy()
    for t in range(1, n_instants):
        if method == "exact":
            state = A[:, t - 1] * state + B[:, t - 1]
        else:
            # Explicit Euler can diverge (step >> time constant of C); overflow is expected and kept as inf/nan.
            with np.errstate(over="ignore", invalid="ignore"):
                state = state + SAMPLING_INTERVAL * (dilution_rate * (feed[:, t - 1] - state)
                                                     - k0 * np.exp(-PLANT.E_R / temperature[:, t - 1]) * state)
        estimate[:, t] = state
        if reset_at_labels and has_analysis[t]:
            state = measured_concentration[:, t].copy()
    return estimate


# ------------------------------------------------------------------ data preparation for the data-driven models
class Standardiser:
    """Scales inputs and output with statistics computed ONLY on the training data (avoids information leakage).

    Attributes:
        L, inputs: window length and measured variables.
        mx, sx: mean and standard deviation of each windowed input feature.
        my, sy: mean and standard deviation of C at the training labels.
    """

    def __init__(self, d_train: Dataset, L: int, inputs: list[str] = INPUTS, interval: int = LAB_INTERVAL) -> None:
        self.L, self.inputs = L, inputs
        windowed = D.windows(D.input_matrix(d_train, inputs), L)
        flat = windowed.reshape(-1, windowed.shape[-1])
        self.mx = flat.mean(0)
        self.sx = flat.std(0) + _STD_EPSILON
        labels = d_train["C"][:, D.label_mask(windowed.shape[1], interval)]
        self.my, self.sy = float(labels.mean()), float(labels.std() + _STD_EPSILON)

    def X(self, d: Dataset) -> np.ndarray:
        """Standardised input windows of a data dictionary, shaped (n_sets, n_instants, L · n_inputs)."""
        return (D.windows(D.input_matrix(d, self.inputs), self.L) - self.mx) / self.sx


class PLSSensor:
    """PLS regression of C on the standardised input windows (hp: window length L and number of components ncomp)."""

    def __init__(self, hp: Hyperparameters, inputs: list[str] = INPUTS) -> None:
        self.hp, self.inputs = hp, inputs

    def fit(self, d_train: Dataset, interval: int = LAB_INTERVAL, label_mask: np.ndarray | None = None) -> PLSSensor:
        """Fits on the labelled instants: the regular analyses every `interval` min, or `label_mask` when given
        (shape (n_sets, n_instants), used when the data mix history and deployment days). Returns self."""
        self.std = Standardiser(d_train, self.hp["L"], self.inputs, interval)
        X = self.std.X(d_train)
        labels = D.label_mask(X.shape[1], interval) if label_mask is None else label_mask
        if labels.ndim == 1:   # same instants in every data set
            X_labelled = X[:, labels].reshape(-1, X.shape[-1])
            y_labelled = d_train["C"][:, labels].reshape(-1)
        else:                  # one mask per data set
            X_labelled = X[labels]
            y_labelled = d_train["C"][labels]
        # PLS cannot have more components than features or than samples - 1.
        n_components = int(min(self.hp["ncomp"], X_labelled.shape[1], X_labelled.shape[0] - 1))
        self.m = PLSRegression(n_components=n_components, scale=False).fit(
            X_labelled, (y_labelled - self.std.my) / self.std.sy)
        return self

    def predict(self, d: Dataset) -> np.ndarray:
        """Estimates of C at every instant, shaped (n_sets, n_instants)."""
        X = self.std.X(d)
        n_sets, n_instants, n_features = X.shape
        return (self.m.predict(X.reshape(-1, n_features)).reshape(n_sets, n_instants)) * self.std.sy + self.std.my


# ------------------------------------------------------------------ networks M1–M4
class Network(nn.Module):
    """MLP with tanh hidden layers; the output is either free (C = my + sy·z) or bounded (0 < C < ub)."""

    def __init__(self, n_in: int, width: int, layers: int, hard_bound: bool, my: float, sy: float,
                 typical_ub: float) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        in_features = n_in
        for _ in range(layers):
            modules += [nn.Linear(in_features, width), nn.Tanh()]
            in_features = width
        modules += [nn.Linear(in_features, 1)]
        self.mlp = nn.Sequential(*modules)
        self.hard_bound, self.my, self.sy = hard_bound, my, sy
        # With a hard bound: C = ub · sigmoid(z0 + s·z), with z0 and s chosen so that, at the start of training, the
        # bounded network behaves like the free one (C ≈ my + sy·z): M2 differs from M1 only by the constraint.
        if hard_bound:
            # clipped to [eps, 1 - eps] so that the logit is finite even if my >= typical ub (as torch.logit(eps))
            mean_fraction = float(np.clip(my / typical_ub, LOGIT_EPS, 1 - LOGIT_EPS))
            self.z0 = float(np.log(mean_fraction / (1 - mean_fraction)))
            self.s = float(sy / (my * (1 - mean_fraction)))

    def forward(self, x: torch.Tensor, ub: torch.Tensor) -> torch.Tensor:
        """x: standardised windows (..., n_in); ub: physical upper bound of C at the same instants."""
        z = self.mlp(x).squeeze(-1)
        if self.hard_bound:  # 0 < C < ub by construction (hard constraint)
            return ub * torch.sigmoid(self.z0 + self.s * z)
        return self.my + self.sy * z  # free output (may leave the bounds)


def _t(a: np.ndarray) -> torch.Tensor:
    """NumPy array -> float32 tensor on DEVICE."""
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=DEVICE)


def _tensors(d: Dataset, std: Standardiser, k0_physics_factor: float = 1.0, interval: int = LAB_INTERVAL,
             label_mask: np.ndarray | None = None) -> dict[str, torch.Tensor]:
    """Tensors used by the losses: X (inputs), ub (upper bound), A and B (exact discretisation), y (measured C),
    lab (label mask), Ci and kT (for the Euler residual).

    label_mask (optional, (n_sets, n_instants) boolean) overrides the regular labels: used when the data mix history
    days (6 analyses per day) and deployment days (1 analysis per day).
    """
    X = std.X(d)
    A, B = D.affine_map(d["Ci"], d["T"], k0=PLANT.k0 * k0_physics_factor)
    labels = np.broadcast_to(D.label_mask(X.shape[1], interval), d["C"].shape) if label_mask is None else label_mask
    return dict(X=_t(X), ub=_t(D.upper_bound(d["Ci"])), A=_t(A), B=_t(B), y=_t(d["C"]),
                lab=torch.as_tensor(np.ascontiguousarray(labels), device=DEVICE), Ci=_t(d["Ci"]),
                kT=_t(PLANT.k0 * k0_physics_factor * np.exp(-PLANT.E_R / d["T"])))


def physics_residual(Chat: torch.Tensor, tz: dict[str, torch.Tensor], form: str = "exact") -> torch.Tensor:
    """Mass-balance violation of consecutive estimates, evaluated at ALL instants (labelled or not) from MAX_WINDOW-1.

      'exact': R = C^[t+1] - (A[t] C^[t] + B[t])                            (used in this work)
      'euler': R = (C^[t+1]-C^[t])/dt - [Q/V (Ci[t]-C^[t]) - k(T[t]) C^[t]]
    """
    first = MAX_WINDOW - 1
    current, following = Chat[:, first:-1], Chat[:, first + 1:]
    if form == "exact":
        return following - (tz["A"][:, first:] * current + tz["B"][:, first:])
    dilution_rate = PLANT.Q / PLANT.V
    return ((following - current) / SAMPLING_INTERVAL
            - (dilution_rate * (tz["Ci"][:, first:-1] - current) - tz["kT"][:, first:-1] * current))


def losses(net: Network, tz: dict[str, torch.Tensor], lam: float,
           form: str = "exact") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (total loss, data loss, physics loss); both terms are scaled by the standard deviation of C.

    total = data + lam · physics. With lam = 0 the network is evaluated only at the labelled instants (faster).
    """
    labels = tz["lab"]
    if lam == 0:
        labelled_estimates = net(tz["X"][labels], tz["ub"][labels])
        data_loss = ((labelled_estimates - tz["y"][labels]) / net.sy).pow(2).mean()
        return data_loss, data_loss, torch.zeros((), device=DEVICE)
    estimates = net(tz["X"], tz["ub"])
    data_loss = ((estimates[labels] - tz["y"][labels]) / net.sy).pow(2).mean()
    physics_loss = (physics_residual(estimates, tz, form) / net.sy).pow(2).mean()
    return data_loss + lam * physics_loss, data_loss, physics_loss


def new_network(kind: str, hp: Hyperparameters, std: Standardiser, d_train: Dataset,
                inputs: list[str] = INPUTS) -> Network:
    """Builds an untrained network of the given kind on DEVICE."""
    hard_bound, _ = NETWORKS[kind]
    typical_upper_bound = float(np.mean(D.upper_bound(d_train["Ci"])))
    return Network(len(inputs) * hp["L"], hp["width"], hp["layers"], hard_bound, std.my, std.sy,
                   typical_upper_bound).to(DEVICE)


def _penalty_weight(kind: str, hp: Hyperparameters) -> float:
    """λ of the physics penalty: hp["lam"] for M3/M4, 0 for M1/M2."""
    _, has_penalty = NETWORKS[kind]
    return float(hp["lam"]) if has_penalty else 0.0


def train_network(kind: str, hp: Hyperparameters, d_train: Dataset, d_valid: Dataset, seed: int, form: str = "exact",
                  k0_physics_factor: float = 1.0, interval: int = LAB_INTERVAL, inputs: list[str] = INPUTS,
                  max_epochs: int = MAX_EPOCHS, history: bool = False) -> Model:
    """Trains one network (M1–M4) with Adam (full batch) and early stopping on the RMSE at the validation labels.

    The stopping/selection criterion is the SAME for the four networks. Validation is evaluated every EVAL_EVERY
    epochs; training stops after PATIENCE epochs without improvement and the best weights are restored.

    Args:
        kind: "M1"…"M4".  hp: L, layers, width, lr, wd and (M3/M4) lam.
        d_train, d_valid: training and validation data dictionaries.
        seed: torch seed (weight initialisation).
        form: residual form of the physics penalty ('exact' or 'euler').
        k0_physics_factor: k0 used by the penalty / nominal k0.
        interval: interval between labels (min).  inputs: measured variables.
        max_epochs: maximum number of epochs.  history: keep (epoch, data loss, physics loss, validation RMSE).

    Returns:
        model dictionary (see the module docstring).
    """
    penalty_weight = _penalty_weight(kind, hp)
    torch.manual_seed(seed)
    std = Standardiser(d_train, hp["L"], inputs, interval)
    training_tensors = _tensors(d_train, std, k0_physics_factor, interval)
    X_valid = std.X(d_valid)
    valid_labels = D.label_mask(X_valid.shape[1], interval)
    X_valid = _t(X_valid[:, valid_labels])
    ub_valid = _t(D.upper_bound(d_valid["Ci"])[:, valid_labels])
    y_valid = _t(d_valid["C"][:, valid_labels])
    net = new_network(kind, hp, std, d_train, inputs)
    optimiser = torch.optim.Adam(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    best_rmse, best_state, epochs_without_improvement, training_history = np.inf, None, 0, []
    for epoch in range(1, max_epochs + 1):
        optimiser.zero_grad()
        total_loss, data_loss, physics_loss = losses(net, training_tensors, penalty_weight, form)
        total_loss.backward()
        optimiser.step()
        if epoch % EVAL_EVERY != 0:
            continue
        with torch.no_grad():
            rmse_valid = float((net(X_valid, ub_valid) - y_valid).pow(2).mean().sqrt())
        if history:
            training_history.append((epoch, float(data_loss.detach()), float(physics_loss.detach()), rmse_valid))
        if rmse_valid < best_rmse - 1e-9:
            best_rmse, best_state, epochs_without_improvement = rmse_valid, copy.deepcopy(net.state_dict()), 0
            continue
        epochs_without_improvement += EVAL_EVERY
        if epochs_without_improvement >= PATIENCE:
            break
    if best_state is not None:   # None: validation never improved (diverged, nan); rmse_valid stays inf
        net.load_state_dict(best_state)
    return dict(net=net, std=std, rmse_valid=best_rmse, epochs=epoch, hist=training_history, kind=kind, hp=hp,
                k0_physics_factor=k0_physics_factor, inputs=inputs)


def predict_network(m: Model, d: Dataset, chunk: int = 50) -> np.ndarray:
    """Estimates of C (float64, (n_sets, n_instants)); evaluated in chunks of data sets to limit GPU memory."""
    predictions = []
    with torch.no_grad():
        for first in range(0, d["Ci"].shape[0], chunk):
            part = D.subset(d, slice(first, first + chunk))
            estimates = m["net"](_t(m["std"].X(part)), _t(D.upper_bound(part["Ci"])))
            predictions.append(estimates.cpu().numpy().astype(np.float64))
    return np.concatenate(predictions, axis=0)


def fine_tune(m: Model, d: Dataset, label_mask: np.ndarray, epochs: int = FINE_TUNE_EPOCHS, form: str = "exact") -> Model:
    """Retrains from the current weights on a window of data (history days + deployment days).

    The labels are given by label_mask ((n_sets, n_instants) boolean) and the standardisation of the original model
    is kept. Returns a new model dictionary; the original model is not modified.
    """
    tuned = dict(m)
    tuned["net"] = copy.deepcopy(m["net"])
    penalty_weight = _penalty_weight(m["kind"], m["hp"])
    window_tensors = _tensors(d, m["std"], m.get("k0_physics_factor", 1.0), label_mask=label_mask)
    optimiser = torch.optim.Adam(tuned["net"].parameters(), lr=m["hp"]["lr"], weight_decay=m["hp"]["wd"])
    for _ in range(epochs):
        optimiser.zero_grad()
        total_loss, _, _ = losses(tuned["net"], window_tensors, penalty_weight, form)
        total_loss.backward()
        optimiser.step()
    return tuned


# ------------------------------------------------------------------ search space (the same for all models)
def load_network(kind: str, hp: Hyperparameters, d_train: Dataset, path: str, inputs: list[str] = INPUTS) -> Model:
    """Rebuilds a trained network from its saved weights (the standardisation is recomputed from d_train)."""
    std = Standardiser(d_train, hp["L"], inputs, LAB_INTERVAL)
    net = new_network(kind, hp, std, d_train, inputs)
    net.load_state_dict(torch.load(path, map_location=DEVICE))
    return dict(net=net, std=std, kind=kind, hp=hp, k0_physics_factor=1.0, inputs=inputs)


def get_network(kind: str, hp: Hyperparameters, r: int, dtr: Dataset, dva: Dataset) -> Model:
    """Network of replicate r: loaded from cache/networks if step 5 already trained it, otherwise trained and saved."""
    path = os.path.join(D.NETS, f"network_{kind}_r{r:02d}.pt")
    if os.path.exists(path):
        return load_network(kind, hp, dtr, path)
    model = train_network(kind, hp, dtr, dva, seed=r)
    torch.save(model["net"].state_dict(), path + ".tmp")
    os.replace(path + ".tmp", path)
    return model
