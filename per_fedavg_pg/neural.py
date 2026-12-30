"""Continuous navigation: constants of the environment and of the neural policy.

Environment: position p in [-1, 1]^2, eight actions that move the agent by 0.15 in one of eight compass directions
(clipped to the box), reward 1 within distance 0.2 of the goal at every time step t = 0, ..., H = 20, gamma = 0.9.
Episodes start uniformly in the box.

Policy: network with two inputs, 32 tanh units and a softmax over the eight actions (360 parameters).
"""
import numpy as np

H, GAMMA, STEP, GOAL_R = 20, 0.9, 0.15, 0.2
NA, NH = 8, 32                                                  # actions, hidden units
D = 2 * NH + NH + NH * NA + NA
DIRS = np.stack([np.array([np.cos(t), np.sin(t)]) for t in 2 * np.pi * np.arange(NA) / NA])
DISC = GAMMA ** np.arange(H + 1)


def init_theta(seed=123):
    """The common initial network."""
    rng = np.random.default_rng(seed)
    W1, W2 = rng.normal(scale=0.5, size=(2, NH)), rng.normal(scale=0.1, size=(NH, NA))
    return np.concatenate([W1.ravel(), np.zeros(NH), W2.ravel(), np.zeros(NA)])
