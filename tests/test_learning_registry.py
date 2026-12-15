"""Tests for atomic registry writes, corrupt recovery, and BatchNorm single-clip inference."""
import json

import pytest
import torch

from tmbench import learning


def _dummy_features(dur: float = 30.0) -> learning.ClipFeatures:
    return learning.ClipFeatures(
        duration_sec=dur, fps=15.0,
        of_raw_count=20.0, of_pace_per_min=40.0, of_active_ratio=0.9,
        of_energy_mean=0.5, of_energy_std=0.2, of_energy_95p=1.1,
        of_fft_peak_hz=0.8, of_fft_power_ratio=0.2, of_symmetry_ratio=0.95,
        hl_raw_count=0.0, hl_detection_rate=0.0, hl_wrist_disp_mean=0.0, hl_finger_speed_mean=0.0,
        me_raw_count=0.0, repnet_raw_count=0.0, repnet_confidence=0.5,
        cycle_cv_pct=20.0, n_pauses=0, pause_time_sec=0.0,
        is_with_glasses=1.0, is_motif_a=1.0, is_motif_b=0.0,
    )


def test_registry_atomic_backup_and_recovery(tmp_path, monkeypatch):
    reg_file = tmp_path / "ground_truth_registry.json"
    bak_file = tmp_path / "ground_truth_registry.json.bak"
    ckpt_file = tmp_path / "adaptive_pytorch_calibrator.pt"
    monkeypatch.setattr(learning, "LEARNING_DIR", tmp_path)
    monkeypatch.setattr(learning, "REGISTRY_FILE", reg_file)
    monkeypatch.setattr(learning, "REGISTRY_BACKUP", bak_file)
    monkeypatch.setattr(learning, "CHECKPOINT_PATH", ckpt_file)

    cl = learning.ContinuousLearner()
    assert cl.read_registry() == []

    n1 = cl.add_ground_truth("C1", "v1.mp4", 0.0, 30.0, 15.0, _dummy_features())
    n2 = cl.add_ground_truth("C2", "v2.mp4", 0.0, 30.0, 18.0, _dummy_features())
    assert (n1, n2) == (1, 2)
    assert bak_file.exists()

    # Corrupt primary file; backup should recover both records and preserve corrupt copy
    reg_file.write_text("{corrupt json", encoding="utf-8")
    recovered = cl.read_registry()
    assert len(recovered) == 2
    assert list(tmp_path.glob("ground_truth_registry.json.corrupt_*"))

    # If both primary and backup are corrupt, raise RuntimeError rather than returning []
    reg_file.write_text("{corrupt", encoding="utf-8")
    bak_file.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(RuntimeError):
        cl.read_registry()


def test_batchnorm_applied_in_eval_single_sample():
    model = learning.ChikankariCycleNet.create_model()
    with torch.no_grad():
        model.norm.running_mean.fill_(10.0)
        model.norm.running_var.fill_(4.0)
    model.eval()
    x_single = torch.full((1, 28), 10.0)
    c_single = torch.full((1, 4), 20.0)
    pred_eval, _, _, _ = model(x_single, c_single)

    # Compare against unnormalized forward pass to verify running stats normalized x_single to ~0
    x_zero = torch.zeros((1, 28))
    with torch.no_grad():
        model.norm.running_mean.zero_()
        model.norm.running_var.fill_(1.0)
    pred_zero, _, _, _ = model(x_zero, c_single)
    assert torch.allclose(pred_eval, pred_zero, atol=1e-4)
    assert json.dumps([float(pred_eval.item())])
