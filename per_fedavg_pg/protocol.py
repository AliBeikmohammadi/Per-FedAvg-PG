"""Common protocol of the experiments.

* All methods use the same total number of local steps and of trajectories per local step (30).
* In the comparisons between methods, the step size beta and the number tau of local steps per round are
  tuned separately for every method, population family and adaptation step size alpha, on seeds that are not
  used for the evaluation. More local steps mean fewer rounds.
* All methods are evaluated after the same adaptation step of size alpha.
"""
import numpy as np

STEPS, TAU = 1600, 5                                                            # tabular tasks: total number of local steps, default tau


def batches(rule, trajectories=30):
    """m_in, m_h, m_out for a number of trajectories per agent and local step (FedAvg-PG pools the three batches)."""
    return (trajectories // 2, 0, trajectories // 2) if rule == 'fo' else (trajectories // 3,) * 3


BATCHES = {rule: batches(rule) for rule in ('exact', 'fo', 'fedavg')}
STEP_SIZES = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
LOCAL_STEPS = [1, 2, 5, 10, 20, 40, 80, 160]
TUNING_SEEDS, SEEDS = range(100, 105), range(20)

# name: (update rule, estimate of the Hessian)
METHODS = {'exact': ('exact', 'causal'), 'lvc': ('exact', 'lvc'), 'plain': ('exact', 'plain'), 'fo': ('fo', 'causal'), 'fedavg': ('fedavg', 'causal')}


def train(population, method, alpha, beta, seed, rounds, tau=TAU, trajectories=30):
    """Train from the uniform policy with tau local steps per round. Returns {round: parameter} for the given rounds."""
    rule, estimate = METHODS[method]
    rng, theta, out = np.random.default_rng(seed), np.zeros((population.S, population.A)), {}
    for k in range(1, max(rounds) + 1):
        population.round(theta, rng, rule, alpha, beta, tau, *batches(rule, trajectories), estimate)
        if k in rounds:
            out[k] = theta.copy()
    return out


def final_policy(population, method, alpha, beta, tau, seed, trajectories=30):
    """Parameter after STEPS local steps, that is, after STEPS / tau rounds."""
    return train(population, method, alpha, beta, seed, [STEPS // tau], tau, trajectories)[STEPS // tau]


def adapted_returns(population, theta, alpha):
    """Exact returns of all agents before and after one exact adaptation step."""
    before, after = np.zeros(population.n), np.zeros(population.n)
    for i in range(population.n):
        before[i], g = population.exact(i, theta)
        after[i] = population.exact(i, theta + alpha * g)[0]
    return before, after


def adapted_returns_sampled(population, theta, alpha, m, seed, draws=20):
    """Exact returns after an adaptation step that is estimated from m trajectories (mean over the draws)."""
    rng, out = np.random.default_rng(seed), np.zeros(population.n)
    for i in range(population.n):
        for _ in range(draws):
            g = population.gradient_estimate(i, theta, m, rng.random(population.uniforms(m)))
            out[i] += population.exact(i, theta + alpha * g)[0] / draws
    return out


def meta_gradients(population, theta, alpha):
    """Exact gradients of F_1, ..., F_n at theta."""
    out = []
    for i in range(population.n):
        g = population.exact(i, theta + alpha * population.exact(i, theta)[1])[1]
        out.append(g + alpha * population.exact_hessian_product(i, theta, g))
    return np.array(out)


def stationarity(population, theta, alpha):
    """Squared norm of the exact meta-gradient, and squared dissimilarity zeta_F^2 of the agents."""
    G = meta_gradients(population, theta, alpha)
    mean = G.mean(0)
    return float((mean ** 2).sum()), float(((G - mean) ** 2).sum() / population.n)


def hessian_norm(population, i, theta, eps=1e-5):
    """Spectral norm of the exact Hessian of J_i."""
    H = np.zeros((theta.size, theta.size))
    for j in range(theta.size):
        e = np.zeros(theta.size)
        e[j] = eps
        e = e.reshape(theta.shape)
        H[:, j] = (population.exact(i, theta + e)[1] - population.exact(i, theta - e)[1]).ravel() / (2 * eps)
    return float(np.linalg.norm((H + H.T) / 2, 2))


def standard_error(x, axis=0):
    return np.std(x, axis=axis, ddof=1) / np.sqrt(np.shape(x)[axis])
