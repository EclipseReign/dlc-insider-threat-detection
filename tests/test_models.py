import numpy as np
import torch
from sklearn.metrics import average_precision_score
from insider_dlc.mlp import (
    BinaryFocalLossWithLogits,
    ResidualBehavioralMLP,
    TemperatureScaler,
    compute_ece_and_brier,
    train_single_mlp,
)


def test_residual_mlp_shapes_params_and_seed_determinism():
    torch.manual_seed(42)
    m1 = ResidualBehavioralMLP(in_dim=40)
    torch.manual_seed(42)
    m2 = ResidualBehavioralMLP(in_dim=40)
    m1.eval()
    m2.eval()
    x = torch.randn(32, 40)
    out1, out2 = m1(x), m2(x)
    assert out1.shape == (32,)
    assert torch.allclose(out1, out2)
    assert m1.count_parameters() > 50_000
    m1.train()
    m1(x).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m1.parameters())


def test_focal_loss_matches_bce_when_gamma_zero():
    logits = torch.tensor([-2.0, 0.0, 2.5], dtype=torch.float32)
    targets = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32)
    focal = BinaryFocalLossWithLogits(alpha=0.5, gamma=0.0)(logits, targets)
    bce = 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    assert torch.isclose(focal, bce, atol=1e-6)


def test_temperature_scaler_preserves_pr_auc_and_improves_or_matches_brier():
    rng = np.random.default_rng(1)
    y = np.zeros(1000, dtype=int)
    y[:20] = 1
    logits = np.where(y == 1, rng.normal(4.0, 1.0, 1000), rng.normal(-1.5, 1.0, 1000))
    raw_p = 1.0 / (1.0 + np.exp(-logits))
    scaler = TemperatureScaler().fit(logits, y)
    cal_p = scaler.predict_proba(logits)
    assert scaler.temperature > 0.0
    assert np.isclose(average_precision_score(y, raw_p), average_precision_score(y, cal_p), atol=1e-6)
    raw_cal = compute_ece_and_brier(y, raw_p)
    new_cal = compute_ece_and_brier(y, cal_p)
    assert new_cal["brier"] <= raw_cal["brier"] + 1e-6


def test_train_single_mlp_restores_best_val_pr_auc_checkpoint():
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(800, 16)).astype(np.float32)
    y_tr = np.zeros(800, dtype=int)
    y_tr[:20] = 1
    X_tr[:20, :3] += 2.5
    X_va = rng.normal(size=(400, 16)).astype(np.float32)
    y_va = np.zeros(400, dtype=int)
    y_va[:10] = 1
    X_va[:10, :3] += 2.5

    run = train_single_mlp(
        X_tr,
        y_tr,
        X_va,
        y_va,
        loss_type="weighted_bce",
        pos_weight=10.0,
        focal_alpha=0.75,
        focal_gamma=2.0,
        lr=3e-3,
        weight_decay=1e-3,
        dropout=0.2,
        batch_size=128,
        max_epochs=10,
        patience=4,
        seed=42,
        device="cpu",
    )
    assert run["best_val_pr_auc"] >= run["history"]["val_pr_auc"][-1] - 1e-6
    assert run["best_val_pr_auc"] > 0.7
    assert run["train_time_s"] > 0.0
    assert run["param_count"] == run["model"].count_parameters()


def test_periodic_embedding_residual_mlp_determinism_and_freq_grads():
    torch.manual_seed(42)
    m1 = ResidualBehavioralMLP(in_dim=30, use_periodic_embedding=True, n_frequencies=8)
    torch.manual_seed(42)
    m2 = ResidualBehavioralMLP(in_dim=30, use_periodic_embedding=True, n_frequencies=8)
    m1.eval()
    m2.eval()
    x = torch.randn(16, 30)
    assert torch.allclose(m1(x), m2(x))
    assert m1.count_parameters() > 150_000
    m1.train()
    m1(x).sum().backward()
    assert m1.periodic_emb.freqs.grad is not None
    assert torch.isfinite(m1.periodic_emb.freqs.grad).all()
