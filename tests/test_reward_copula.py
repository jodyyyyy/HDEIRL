import numpy as np

from hdeirl.reward_copula import density, fit


def test_interaction_sign_spectrum_and_likelihood():
    rng = np.random.default_rng(4025)
    z = rng.standard_normal((90, 128, 4))
    spec = dict(min_eigenvalue=0.75, max_eigenvalue=1.75, joint_kl_limit=0.125)
    for sign in (-1, 1):
        reward = sign*z[:,:,0]*z[:,:,1]
        covariance, _, _ = fit(z,reward,spec)
        assert sign*covariance[0,1] > 0.20
        np.testing.assert_allclose(covariance.diagonal(), 1)
        values = np.linalg.eigvalsh(covariance)
        assert values.min() >= 0.75-1e-12 and values.max() <= 1.75+1e-12
        assert -np.log(values).sum()/2 <= 0.125+1e-12
        held = rng.standard_normal((120000,4))
        weights, stats = density(covariance,held)
        assert abs(np.mean(weights*held[:,0]*held[:,1]) - covariance[0,1]) < 0.025
        assert abs(stats["mean_weight"]-1) < 0.01
        assert abs(stats["analytic_ess"]-stats["empirical_ess"]) < 0.015


def test_zero_return_gives_unit_likelihood():
    z = np.random.default_rng(584).standard_normal((4,8,3))
    covariance, _, eigen = fit(z,np.ones((4,8)),dict(min_eigenvalue=.75,max_eigenvalue=1.75,joint_kl_limit=.125))
    assert eigen == 0
    weights, stats = density(covariance,z)
    np.testing.assert_array_equal(weights,np.ones(z.shape[:-1]))
    assert stats["empirical_ess"] == stats["analytic_ess"] == 1.


def test_direct_identity_and_common_prefix():
    from hdeirl.direct_copula import block, roots

    class Env:
        def reset(self, seed):
            self.state=np.full(2, seed/100.)
            self.count=0
            return self.state.copy()

        def step(self, action):
            self.state+=action
            self.count+=1
            return self.state.copy(), self.state.prod(), self.count==15, {}

    cfg=dict(action_seed=20,episode_steps=15,return_horizon=4,reset_seed=60,discount=.95)
    direction=dict(covariance=np.eye(2),signs=[-1,1])
    r=block(Env(),roots(direction),cfg,0)
    assert r["returns"]["fitted"]==r["returns"]["independent"]==r["returns"]["shuffled"]
    assert r["transitions"]==6*(r["offset"]+4)
