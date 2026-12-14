"""Custom PyTorch ResidualBehavioralMLP, imbalance losses, probability calibration, and multi-seed runner."""

from __future__ import annotations

import copy
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score

from insider_dlc.config import MAX_FPR_CAP, SEEDS
from insider_dlc.evaluation import (
    compute_classification_metrics,
    profile_inference_latency,
    select_operating_threshold,
)


def set_all_seeds(seed: int, use_cuda: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BinaryFocalLossWithLogits(nn.Module):
    """Numerically stable binary focal loss operating directly on raw logits."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        return focal.mean()


class ResidualBottleneckBlock(nn.Module):
    """Pre-Norm bottleneck residual MLP block for tabular behavioral interactions."""

    def __init__(self, dim: int = 256, bottleneck_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, bottleneck_dim)
        self.norm2 = nn.LayerNorm(bottleneck_dim)
        self.act = nn.SiLU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(bottleneck_dim, dim)
        self.drop2 = nn.Dropout(dropout)
        # Small-scale residual projection init stabilizes early training under strong class weighting
        nn.init.xavier_uniform_(self.fc2.weight, gain=0.2)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = self.fc1(h)
        h = self.norm2(h)
        h = self.act(h)
        h = self.drop1(h)
        h = self.fc2(h)
        h = self.drop2(h)
        return x + h


class PeriodicEmbedding(nn.Module):
    """Learnable Fourier/Periodic Numerical Embeddings (Gorishniy et al., NeurIPS 2022).

    Mitigates tabular MLP spectral bias by mapping each scalar feature x to
    [x, sin(2*pi*c*x), cos(2*pi*c*x)], enabling sharp behavioral threshold resolution.
    """

    def __init__(self, in_dim: int, n_frequencies: int = 8, init_scale: float = 0.5) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.n_frequencies = int(n_frequencies)
        self.freqs = nn.Parameter(torch.randn(self.in_dim, self.n_frequencies) * float(init_scale))
        self.out_dim = self.in_dim * (1 + 2 * self.n_frequencies)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        return torch.cat([x, torch.sin(angles).flatten(1), torch.cos(angles).flatten(1)], dim=1)


class ResidualBehavioralMLP(nn.Module):
    """Custom tabular Residual MLP with optional Periodic Embeddings, LayerNorm, SiLU, and Bottleneck Skip Blocks."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        bottleneck_dim: int = 128,
        num_blocks: int = 2,
        head_dim: int = 64,
        dropout: float = 0.2,
        init_logit_bias: float = 0.0,
        use_periodic_embedding: bool = True,
        n_frequencies: int = 8,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.use_periodic_embedding = bool(use_periodic_embedding)
        self.periodic_emb = PeriodicEmbedding(in_dim, n_frequencies=n_frequencies) if self.use_periodic_embedding else None
        stem_in_dim = self.periodic_emb.out_dim if self.periodic_emb is not None else in_dim
        self.input_proj = nn.Sequential(
            nn.Linear(stem_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [ResidualBottleneckBlock(hidden_dim, bottleneck_dim, dropout) for _ in range(num_blocks)]
        )
        self.head_norm = nn.LayerNorm(hidden_dim)
        self.head_fc1 = nn.Linear(hidden_dim, head_dim)
        self.head_act = nn.SiLU()
        self.head_drop = nn.Dropout(dropout * 0.5)
        self.head_out = nn.Linear(head_dim, 1)
        if init_logit_bias != 0.0:
            nn.init.constant_(self.head_out.bias, float(init_logit_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.periodic_emb is not None:
            x = self.periodic_emb(x)
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.head_norm(h)
        h = self.head_fc1(h)
        h = self.head_act(h)
        h = self.head_drop(h)
        return self.head_out(h).squeeze(-1)

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))


class TemperatureScaler:
    """Strictly monotonic post-hoc logit calibration z_cal = z / T + b (T > 0), fitted on Validation."""

    def __init__(self) -> None:
        self.temperature: float = 1.0
        self.bias: float = 0.0
        self._fitted: bool = False

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_clip = np.clip(z, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z_clip))

    def fit(self, val_logits: np.ndarray, y_val: np.ndarray) -> "TemperatureScaler":
        z = np.asarray(val_logits, dtype=np.float64)
        y = np.asarray(y_val, dtype=np.float64)

        def nll(params: np.ndarray) -> float:
            log_t, b = float(params[0]), float(params[1])
            t = math.exp(np.clip(log_t, -3.0, 3.0))
            scaled = np.clip(z / t + b, -40.0, 40.0)
            # Stable binary cross-entropy: max(s,0) - s*y + log(1 + exp(-|s|))
            loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
            reg = 1e-5 * (log_t * log_t + b * b)
            return float(np.mean(loss) + reg)

        # Initialize bias near empirical log-odds difference
        p_emp = float(np.clip(np.mean(y), 1e-5, 1.0 - 1e-5))
        init_b = math.log(p_emp / (1.0 - p_emp)) - float(np.mean(z))
        res = minimize(nll, x0=np.array([0.0, init_b], dtype=np.float64), method="L-BFGS-B", bounds=[(-3.0, 3.0), (-20.0, 20.0)])
        self.temperature = float(math.exp(np.clip(float(res.x[0]), -3.0, 3.0)))
        self.bias = float(res.x[1])
        self._fitted = True
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64)
        return self._sigmoid(z / self.temperature + self.bias)


def compute_ece_and_brier(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> dict:
    """Compute Expected Calibration Error (ECE), Brier score, and reliability bin statistics."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_conf: list[float] = []
    bin_acc: list[float] = []
    bin_counts: list[int] = []
    n = max(len(y), 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        bin_counts.append(cnt)
        if cnt > 0:
            conf = float(p[mask].mean())
            acc = float(y[mask].mean())
            bin_conf.append(conf)
            bin_acc.append(acc)
            ece += (cnt / n) * abs(acc - conf)
        else:
            bin_conf.append(float("nan"))
            bin_acc.append(float("nan"))

    return {
        "ece": float(ece),
        "brier": brier,
        "bin_conf": bin_conf,
        "bin_acc": bin_acc,
        "bin_counts": bin_counts,
    }


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    n = len(X)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = torch.from_numpy(np.ascontiguousarray(X[start:end], dtype=np.float32)).to(device)
        out[start:end] = model(xb).detach().cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out


def _make_criterion(loss_type: str, pos_weight: float | None, focal_alpha: float, focal_gamma: float, device: torch.device) -> nn.Module:
    if loss_type == "weighted_bce":
        pw = torch.tensor([float(pos_weight if pos_weight is not None else 1.0)], dtype=torch.float32, device=device)
        return nn.BCEWithLogitsLoss(pos_weight=pw)
    if loss_type == "focal":
        return BinaryFocalLossWithLogits(alpha=focal_alpha, gamma=focal_gamma)
    raise ValueError(f"Unsupported loss_type: {loss_type}")


def train_single_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    loss_type: str = "weighted_bce",
    pos_weight: float | None = None,
    focal_alpha: float = 0.85,
    focal_gamma: float = 2.0,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    dropout: float = 0.25,
    hidden_dim: int = 256,
    bottleneck_dim: int = 128,
    num_blocks: int = 2,
    head_dim: int = 64,
    use_periodic_embedding: bool = True,
    n_frequencies: int = 8,
    batch_size: int = 2048,
    max_epochs: int = 40,
    patience: int = 8,
    warmup_epochs: int = 3,
    max_fpr: float = MAX_FPR_CAP,
    seed: int = 42,
    device: str | None = None,
) -> dict:
    """Train ResidualBehavioralMLP with AdamW, warmup+CosineLR, Val PR-AUC early stopping, and calibration."""
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    set_all_seeds(seed, use_cuda=(dev.type == "cuda"))

    init_bias = -4.5 if (loss_type == "focal" or (pos_weight is not None and pos_weight <= 10.0)) else 0.0
    model = ResidualBehavioralMLP(
        in_dim=X_train.shape[1],
        hidden_dim=hidden_dim,
        bottleneck_dim=bottleneck_dim,
        num_blocks=num_blocks,
        head_dim=head_dim,
        dropout=dropout,
        init_logit_bias=init_bias,
        use_periodic_embedding=use_periodic_embedding,
        n_frequencies=n_frequencies,
    ).to(dev)

    criterion = _make_criterion(loss_type, pos_weight, focal_alpha, focal_gamma, dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(epoch_idx: int) -> float:
        if warmup_epochs > 0 and epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(warmup_epochs)
        progress = float(epoch_idx - warmup_epochs) / float(max(max_epochs - warmup_epochs, 1))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # Keep tabular tensors GPU-resident (~78 MB fits trivially inside 4 GB GTX 1650 VRAM)
    X_tr_t = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32)).to(dev)
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32)).to(dev)
    X_va_t = torch.from_numpy(np.ascontiguousarray(X_val, dtype=np.float32)).to(dev)
    y_va_t = torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.float32)).to(dev)
    y_val_np = np.asarray(y_val, dtype=np.int32)

    n_train = len(X_train)
    perm_gen = torch.Generator(device=dev)
    perm_gen.manual_seed(seed)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_pr_auc": [], "lr": []}
    best_val_ap = -1.0
    best_epoch = 0
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    epochs_without_improve = 0

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=perm_gen, device=dev)
        tr_loss_tensor = torch.zeros((), dtype=torch.float32, device=dev)
        tr_count = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr_t[idx]
            yb = y_tr_t[idx]

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = len(idx)
            tr_loss_tensor = tr_loss_tensor + loss.detach() * bs
            tr_count += bs

        scheduler.step()

        # Validation forward pass
        model.eval()
        with torch.no_grad():
            va_logits_parts: list[torch.Tensor] = []
            va_loss_sum = 0.0
            for start in range(0, len(X_val), 4096):
                xb_v = X_va_t[start : start + 4096]
                yb_v = y_va_t[start : start + 4096]
                lg_v = model(xb_v)
                va_loss_sum += float(criterion(lg_v, yb_v).item()) * len(xb_v)
                va_logits_parts.append(lg_v)
            va_logits = torch.cat(va_logits_parts, dim=0).cpu().numpy()

        va_ap = float(average_precision_score(y_val_np, va_logits))
        train_loss_ep = float(tr_loss_tensor.item()) / max(tr_count, 1)
        val_loss_ep = va_loss_sum / max(len(X_val), 1)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss_ep)
        history["val_loss"].append(val_loss_ep)
        history["val_pr_auc"].append(va_ap)
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        if va_ap > best_val_ap + 1e-6:
            best_val_ap = va_ap
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                break

    if dev.type == "cuda":
        torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t0

    # Restore best Val PR-AUC checkpoint
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()

    best_val_logits = predict_logits(model, X_val, dev)
    raw_val_probs = TemperatureScaler._sigmoid(best_val_logits)
    calibrator = TemperatureScaler().fit(best_val_logits, y_val_np)
    cal_val_probs = calibrator.predict_proba(best_val_logits)

    cal_before = compute_ece_and_brier(y_val_np, raw_val_probs)
    cal_after = compute_ece_and_brier(y_val_np, cal_val_probs)
    th_info = select_operating_threshold(y_val_np, cal_val_probs, max_fpr=max_fpr)

    return {
        "model": model,
        "calibrator": calibrator,
        "device": str(dev),
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_pr_auc": float(best_val_ap),
        "train_time_s": float(train_time_s),
        "param_count": model.count_parameters(),
        "history": history,
        "val_logits": best_val_logits,
        "val_probs_raw": raw_val_probs,
        "val_probs_cal": cal_val_probs,
        "calibration_val_before": cal_before,
        "calibration_val_after": cal_after,
        "threshold": th_info["threshold"],
        "threshold_info": th_info,
    }


def predict_calibrated_proba(model: nn.Module, calibrator: TemperatureScaler, X: np.ndarray, device: torch.device) -> np.ndarray:
    logits = predict_logits(model, X, device)
    return calibrator.predict_proba(logits)


def tune_and_run_multiseed_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    df_test_meta,
    seeds: tuple[int, ...] = SEEDS,
    max_fpr: float = MAX_FPR_CAP,
    device: str | None = None,
) -> dict:
    """Tune PyTorch ResidualBehavioralMLP on Validation, then evaluate winning config across 3+ seeds on Test."""
    n_pos = max(int(np.sum(y_train == 1)), 1)
    n_neg = max(int(np.sum(y_train == 0)), 1)
    neg_pos_ratio = n_neg / n_pos
    sqrt_ratio = math.sqrt(neg_pos_ratio)

    candidates = [
        # Architectural ablation: Plain Residual MLP (no periodic embeddings)
        {"use_periodic_embedding": False, "n_frequencies": 0, "loss_type": "weighted_bce", "pos_weight": 3.0, "focal_alpha": 0.75, "focal_gamma": 2.0, "lr": 1e-3, "weight_decay": 1e-2, "dropout": 0.25},
        {"use_periodic_embedding": False, "n_frequencies": 0, "loss_type": "focal", "pos_weight": None, "focal_alpha": 0.75, "focal_gamma": 2.0, "lr": 1e-3, "weight_decay": 1e-3, "dropout": 0.25},
        # Full Periodic-Embedding Residual MLP across imbalance losses & regularization
        {"use_periodic_embedding": True, "n_frequencies": 8, "loss_type": "weighted_bce", "pos_weight": 3.0, "focal_alpha": 0.75, "focal_gamma": 2.0, "lr": 1e-3, "weight_decay": 1e-2, "dropout": 0.25},
        {"use_periodic_embedding": True, "n_frequencies": 8, "loss_type": "weighted_bce", "pos_weight": 3.0, "focal_alpha": 0.75, "focal_gamma": 2.0, "lr": 5e-4, "weight_decay": 1e-2, "dropout": 0.30},
        {"use_periodic_embedding": True, "n_frequencies": 8, "loss_type": "weighted_bce", "pos_weight": 8.0, "focal_alpha": 0.75, "focal_gamma": 2.0, "lr": 1e-3, "weight_decay": 1e-2, "dropout": 0.25},
        {"use_periodic_embedding": True, "n_frequencies": 8, "loss_type": "weighted_bce", "pos_weight": round(sqrt_ratio, 2), "focal_alpha": 0.75, "focal_gamma": 2.0, "lr": 1e-3, "weight_decay": 1e-2, "dropout": 0.25},
        {"use_periodic_embedding": True, "n_frequencies": 8, "loss_type": "focal", "pos_weight": None, "focal_alpha": 0.50, "focal_gamma": 2.0, "lr": 1e-3, "weight_decay": 1e-2, "dropout": 0.25},
        {"use_periodic_embedding": True, "n_frequencies": 8, "loss_type": "focal", "pos_weight": None, "focal_alpha": 0.75, "focal_gamma": 2.0, "lr": 1e-3, "weight_decay": 1e-2, "dropout": 0.25},
    ]

    tuning_records: list[dict] = []
    best_cfg: dict | None = None
    best_ap = -1.0

    for cfg in candidates:
        run = train_single_mlp(
            X_train,
            y_train,
            X_val,
            y_val,
            use_periodic_embedding=cfg["use_periodic_embedding"],
            n_frequencies=cfg["n_frequencies"],
            loss_type=cfg["loss_type"],
            pos_weight=cfg["pos_weight"],
            focal_alpha=cfg["focal_alpha"],
            focal_gamma=cfg["focal_gamma"],
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            dropout=cfg["dropout"],
            max_fpr=max_fpr,
            seed=seeds[0],
            device=device,
        )
        tuning_records.append(
            {
                **cfg,
                "best_epoch": run["best_epoch"],
                "val_pr_auc": run["best_val_pr_auc"],
                "val_f1_at_cap": run["threshold_info"]["val_f1"],
                "val_fpr_at_cap": run["threshold_info"]["val_fpr"],
                "train_time_s": round(run["train_time_s"], 3),
            }
        )
        if run["best_val_pr_auc"] > best_ap:
            best_ap = run["best_val_pr_auc"]
            best_cfg = dict(cfg)

    assert best_cfg is not None
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

    seed_runs: list[dict] = []
    for sd in seeds:
        run = train_single_mlp(
            X_train,
            y_train,
            X_val,
            y_val,
            use_periodic_embedding=best_cfg["use_periodic_embedding"],
            n_frequencies=best_cfg["n_frequencies"],
            loss_type=best_cfg["loss_type"],
            pos_weight=best_cfg["pos_weight"],
            focal_alpha=best_cfg["focal_alpha"],
            focal_gamma=best_cfg["focal_gamma"],
            lr=best_cfg["lr"],
            weight_decay=best_cfg["weight_decay"],
            dropout=best_cfg["dropout"],
            max_fpr=max_fpr,
            seed=sd,
            device=str(dev),
        )
        test_logits = predict_logits(run["model"], X_test, dev)
        test_probs_raw = TemperatureScaler._sigmoid(test_logits)
        test_probs_cal = run["calibrator"].predict_proba(test_logits)
        test_metrics = compute_classification_metrics(y_test, test_probs_cal, run["threshold"], df_meta=df_test_meta)

        # Inference latency on GPU (if available) and CPU (apples-to-apples with classical CPU baselines)
        lat_dev = profile_inference_latency(
            lambda x: predict_calibrated_proba(run["model"], run["calibrator"], x, dev),
            X_test,
            n_repeats=10,
        )
        cpu_model = copy.deepcopy(run["model"]).to(torch.device("cpu")).eval()
        lat_cpu = profile_inference_latency(
            lambda x: predict_calibrated_proba(cpu_model, run["calibrator"], x, torch.device("cpu")),
            X_test,
            n_repeats=5,
        )

        run["test_logits"] = test_logits
        run["test_probs_raw"] = test_probs_raw
        run["test_probs_cal"] = test_probs_cal
        run["test_metrics"] = test_metrics
        run["test_calibration_before"] = compute_ece_and_brier(y_test, test_probs_raw)
        run["test_calibration_after"] = compute_ece_and_brier(y_test, test_probs_cal)
        run["inference_ms_per_1k_device"] = lat_dev
        run["inference_ms_per_1k_cpu"] = lat_cpu
        seed_runs.append(run)

    # Aggregate mean +/- std across seeds
    metric_keys = ["pr_auc", "roc_auc", "precision", "recall", "f1_pos", "macro_f1", "weighted_f1", "fpr"]
    summary: dict[str, dict[str, float]] = {}
    for k in metric_keys:
        vals = [r["test_metrics"][k] for r in seed_runs]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1 if len(vals) > 1 else 0))}

    for extra_k, getter in (
        ("train_time_s", lambda r: r["train_time_s"]),
        ("inference_ms_per_1k_device", lambda r: r["inference_ms_per_1k_device"]),
        ("inference_ms_per_1k_cpu", lambda r: r["inference_ms_per_1k_cpu"]),
        ("soc_user_day_recall", lambda r: r["test_metrics"]["soc_metrics"]["user_day_recall_at_budget"] if r["test_metrics"]["soc_metrics"] else float("nan")),
        ("soc_incident_recall", lambda r: r["test_metrics"]["soc_metrics"]["incident_recall_at_budget"] if r["test_metrics"]["soc_metrics"] else float("nan")),
    ):
        vals = [getter(r) for r in seed_runs]
        summary[extra_k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1 if len(vals) > 1 else 0))}

    # Representative seed = median Test PR-AUC seed
    ordered = sorted(range(len(seed_runs)), key=lambda i: seed_runs[i]["test_metrics"]["pr_auc"])
    rep_idx = ordered[len(ordered) // 2]

    return {
        "best_config": best_cfg,
        "tuning_records": tuning_records,
        "seed_runs": seed_runs,
        "summary_mean_std": summary,
        "representative_seed_idx": int(rep_idx),
        "representative_run": seed_runs[rep_idx],
        "param_count": seed_runs[0]["param_count"],
        "device": str(dev),
    }
