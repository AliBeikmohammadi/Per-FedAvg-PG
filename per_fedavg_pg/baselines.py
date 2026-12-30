"""Other personalization methods, which train an individual policy for each training agent.

mixing   agent i deploys lam_i v_i + (1 - lam_i) w with a private v_i and a global w. This is the
         adaptive mixture of APFL, which PfoPG and ZO-APFPG transfer to policy gradients.
shared   agent i deploys a network whose first layer is averaged by the server and whose output
         layer (head) stays on the agent (FedPer, FedRep, PFedRL-Rep).
local    every agent trains alone.

These are implementations of the mechanisms with the same policy-gradient estimates as the other
methods, and not of the exact update rules of the original methods.
"""
import numpy as np

from . import protocol


def tabular_mixing(population, beta, beta_lam, tau, seed):
    """Returns the global policy and the deployed policies of the training agents (15 + 15 trajectories per local step)."""
    rng = np.random.default_rng(seed)
    w, v, lam = np.zeros((population.S, population.A)), np.zeros((population.n, population.S, population.A)), np.full(population.n, 0.5)
    for _ in range(protocol.STEPS // tau):
        population.round_mixing(w, v, lam, rng, beta, beta_lam, tau, 15, 15)
    return w, lam[:, None, None] * v + (1 - lam[:, None, None]) * w


def tabular_local(population, beta, seed, m=30):
    """Returns the policies of the agents after training alone with the same number of trajectories."""
    out = np.zeros((population.n, population.S, population.A))
    for i in range(population.n):
        rng = np.random.default_rng([seed, i])
        for _ in range(protocol.STEPS):
            out[i] += beta * population.gradient_estimate(i, out[i], m, rng.random(population.uniforms(m)))
    return out


SHARED = 3 * 32                                                                 # parameters of the first layer of the network


def network_shared(policy, envs, beta, tau, seed, rounds, m=30):
    """Returns the policy for an unseen agent (shared layer, initial head) and those of the training agents."""
    rng, start = np.random.default_rng(seed), policy.init()
    layer, own = start[:SHARED].copy(), np.repeat(start[None], len(envs), 0)
    for _ in range(rounds):
        total = np.zeros(SHARED)
        for i in rng.choice(len(envs), size=len(envs), replace=False):
            own[i, :SHARED] = layer
            for _ in range(tau):
                own[i] += beta * policy.gradient_estimate(envs[i], own[i], m, rng)
            total += own[i, :SHARED]
        layer = total / len(envs)
    own[:, :SHARED] = layer
    return np.concatenate([layer, start[SHARED:]]), own


def network_mixing(policy, envs, beta, beta_lam, tau, seed, rounds):
    """Returns the global policy and the deployed policies of the training agents."""
    rng, w = np.random.default_rng(seed), policy.init()
    v, lam = np.repeat(w[None], len(envs), 0), np.full(len(envs), 0.5)
    for _ in range(rounds):
        total = np.zeros_like(w)
        for i in rng.choice(len(envs), size=len(envs), replace=False):
            u = w.copy()
            for _ in range(tau):
                g_u = policy.gradient_estimate(envs[i], u, 15, rng)
                g_mix = policy.gradient_estimate(envs[i], lam[i] * v[i] + (1 - lam[i]) * u, 15, rng)
                slope = (g_mix * (v[i] - u)).sum()
                u, v[i] = u + beta * g_u, v[i] + beta * lam[i] * g_mix
                lam[i] = min(max(lam[i] + beta_lam * slope, 0.0), 1.0)
            total += u
        w = total / len(envs)
    return w, lam[:, None] * v + (1 - lam[:, None]) * w


def network_local(policy, envs, beta, seed, steps, m=30):
    out = []
    for i, env in enumerate(envs):
        rng, theta = np.random.default_rng([seed, i]), policy.init()
        for _ in range(steps):
            theta += beta * policy.gradient_estimate(env, theta, m, rng)
        out.append(theta)
    return np.array(out)
