"""Number of local steps per round (tabular, exact evaluation).

Eight agents share the goal, and the actions of k of them are permuted, so k controls how much the agents differ.
The exact variant runs with a fixed total number of 1600 local steps and different numbers tau of local steps per
round. All other parameters are fixed.
"""
from common import np, parallel, protocol, save
from per_fedavg_pg.populations import permuted

KS, TAUS, TOTAL, ALPHA, BETA = [0, 2, 4, 7], [1, 2, 5, 10, 20, 40, 80, 160], 1600, 2.0, 1.0


def run(job):
    """Mean of |grad F|^2 over the second half of 40 checkpoints, largest zeta_F^2, final adapted return."""
    k, tau, seed = job
    population, rng, theta = permuted(k), np.random.default_rng(seed), np.zeros((25, 4))
    rounds, gradient, dissimilarity = TOTAL // tau, [], []
    for r in range(1, rounds + 1):
        population.round(theta, rng, 'exact', ALPHA, BETA, tau, 10, 10, 10, 'causal')
        if r % max(1, rounds // 40) == 0:
            g, z = protocol.stationarity(population, theta, ALPHA)
            gradient.append(g)
            dissimilarity.append(z)
    return np.mean(gradient[len(gradient) // 2:]), np.max(dissimilarity), protocol.adapted_returns(population, theta, ALPHA)[1].mean()


if __name__ == '__main__':
    R = parallel(run, [(k, tau, s) for k in KS for tau in TAUS for s in protocol.SEEDS], 4)
    X = np.array([[[R[(k, tau, s)] for s in protocol.SEEDS] for tau in TAUS] for k in KS])
    save('local_steps', dict(total=TOTAL, alpha=ALPHA, beta=BETA), X=X, k=KS, tau=TAUS)
    for i, k in enumerate(KS):
        print(f'k = {k}, largest squared dissimilarity {X[i, :, :, 1].mean(1).max():.3f}')
        print('  tau            ', ' '.join(f'{tau:7d}' for tau in TAUS))
        print('  1000 |grad F|^2', ' '.join(f'{1e3 * x:7.2f}' for x in X[i, :, :, 0].mean(1)))
        print('  adapted return ', ' '.join(f'{x:7.2f}' for x in X[i, :, :, 2].mean(1)))
