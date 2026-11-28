import pytest
import torch
from torch import nn

from partymimic.networks import Policy, policy_kwargs, supermimic_history
from partymimic.casbot02.casbot02_constants import SPEC


def test_supermimic_actor_scaling_history_and_default_pose_action():
    torch.manual_seed(19)
    pi = Policy(93, 690, 27, enc_hidden=(12,), dec_hidden=(16,), control_profile="supermimic")
    obs = torch.randn(4, 10, 93)
    goal = torch.randn(4, 690)
    obs_terms = obs.split((27, 27, 3, 3, 27, 6), dim=-1)
    goal_terms = goal.view(4, 10, 69).split((27, 27, 3, 6, 3, 3), dim=-1)
    packed = torch.cat([t.reshape(4, -1) for t in obs_terms], dim=-1)
    norm_obs = torch.cat([t.reshape(4, -1) / s for t, s in zip(obs_terms, (1, 5, 2, 1, 1, 1))], dim=-1)
    norm_goal = torch.cat([t / s for t, s in zip(goal_terms, (1, 5, 1, 1, 1, 2))], dim=-1).reshape(4, -1)
    torch.testing.assert_close(supermimic_history(obs), packed)
    assert isinstance(pi.enc[1], nn.SiLU) and isinstance(pi.dec[1], nn.SiLU)
    latent = torch.tanh(pi.enc(norm_goal))
    expected = pi.dec(torch.cat((latent, norm_obs), dim=-1))
    # Neither data collection nor multiple imagined rollout steps change these scales.
    pi.obs_norm.update(obs)
    pi.goal_norm.update(goal)
    torch.testing.assert_close(pi(obs, goal), expected)
    torch.testing.assert_close(pi(obs, goal, z=latent), expected)
    torch.testing.assert_close(pi.supermimic_action(packed, goal), expected)
    with torch.no_grad():
        pi.dec[-1].weight.zero_()
        pi.dec[-1].bias.fill_(25.)
    # No reference skip or output clip: q0 + scale * action is applied by the caller.
    torch.testing.assert_close(pi(obs, goal), torch.full((4, 27), 25.))


def test_legacy_and_supermimic_checkpoint_contracts():
    assert policy_kwargs({}, SPEC) == {"ref_skip": None}
    with pytest.raises(ValueError, match="no action skip"):
        policy_kwargs({"control_profile": "supermimic", "pi_ref_skip": True}, SPEC)
    args = {"control_profile": "supermimic", "goal_frames": 10}
    native = Policy(93, 690, 27, enc_hidden=(8,), dec_hidden=(8,))
    compat = Policy(93, 690, 27, enc_hidden=(8,), dec_hidden=(8,), **policy_kwargs(args, SPEC))
    assert isinstance(native.dec[1], nn.ELU)
    with pytest.raises(RuntimeError):
        compat.load_state_dict(native.state_dict())
