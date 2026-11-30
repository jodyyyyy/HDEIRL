from types import SimpleNamespace

import pytest
import torch

from hdeirl.feedback import PhaseFeature
from hdeirl import phase_reference as pr


def test_group_signs_and_rotation_with_unactuated_nodes(monkeypatch):
    monkeypatch.setattr(PhaseFeature, 'from_config', lambda *args: PhaseFeature([2, 0]))
    cfg = SimpleNamespace(obs_shape={'state': (4,)})
    theta = torch.tensor([[.1, .4, 2.1, -.7], [1.3, .9, -1., .6]])
    for name, ids in [('actuated', [2, 0]), ('unactuated', [1, 3])]:
        feat = pr.reference_feature(cfg, name)
        direction = torch.atan2(theta[:,ids].sin().mean(1), theta[:,ids].cos().mean(1))
        torch.testing.assert_close(feat.observed(theta), (direction[:,None] - theta[:,[2,0]]).sin())
        torch.testing.assert_close(feat.observed(theta), feat.observed(theta + .79))


def test_crossed_interval_resamples_resets_and_training_seeds():
    spec = dict(bootstrap_seed=42, bootstrap_replicates=1000)
    data = pr.crossed([[0., 2., 4.]] * 4, spec)
    assert data['mean'] == pytest.approx(2.)
    assert data['paired_training']['ci95'] == [2., 2.]
    assert data['crossed_ci95'][0] < 2 < data['crossed_ci95'][1]
    assert pr.crossed([[3., 3.]] * 5, spec)['crossed_ci95'] == [3., 3.]
