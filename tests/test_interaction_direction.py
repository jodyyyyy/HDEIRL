import torch

from hdeirl.interaction_direction import curvature_direction


def test_value_interaction_direction_and_separable_control():
    eps = torch.tensor([[0.3, -0.2, 0.5], [-0.3, 0.2, -0.5]], dtype=torch.double)
    u, eigenvalue, slope = curvature_direction(lambda x: x[:,0] * x[:,1] - x[:,1] * x[:,2], eps, 0.7)
    assert eigenvalue > 0 and slope > 0
    assert u[0] * u[1] > 0 and u[1] * u[2] < 0
    for value in (lambda x: x.square().sum(1), lambda x: x.sum(1), lambda x: x.new_tensor(1)):
        zero, eigenvalue, slope = curvature_direction(value, eps, 0.7)
        assert torch.count_nonzero(zero) == 0 and eigenvalue == 0 and slope == 0
