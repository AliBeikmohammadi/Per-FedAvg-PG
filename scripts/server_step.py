"""Server step size (tabular, exact evaluation).

Populations as in local_steps.py. The step of a whole round, eta * beta * tau = 5, the number of local steps
and the number of rounds are fixed. A larger server step size eta thus means proportionally smaller local steps.
"""
from common import np, parallel, protocol, save
from per_fedavg_pg.populations import permuted

KS, ETAS, TAU, STEP, ROUNDS, ALPHA = [0, 2, 4, 7], [1, 2, 4, 8, 16], 20, 5.0, 320, 2.0


def run(job):
    k, eta, seed = job
    population, rng, theta, gradient = permuted(k), np.random.default_rng(seed), np.zeros((25, 4)), []
    for r in range(1, ROUNDS + 1):
        population.round(theta, rng, 'exact', ALPHA, STEP / (eta * TAU), TAU, 10, 10, 10, 'causal', eta=float(eta))
        if r % (ROUNDS // 40) == 0:
            gradient.append(protocol.stationarity(population, theta, ALPHA)[0])
    return np.mean(gradient[len(gradient) // 2:]), protocol.adapted_returns(population, theta, ALPHA)[1].mean()


if __name__ == '__main__':
    R = parallel(run, [(k, eta, s) for k in KS for eta in ETAS for s in protocol.SEEDS], 2)
    X = np.array([[[R[(k, eta, s)] for s in protocol.SEEDS] for eta in ETAS] for k in KS])
    save('server_step', dict(tau=TAU, step=STEP, rounds=ROUNDS, alpha=ALPHA), X=X, k=KS, eta=ETAS)
    for i, k in enumerate(KS):
        print(f'k = {k}: 1000 |grad F|^2', ' '.join(f'{1e3 * x:6.2f}' for x in X[i, :, :, 0].mean(1)),
              '| adapted return', ' '.join(f'{x:5.2f}' for x in X[i, :, :, 1].mean(1)), f'| eta = {ETAS}')
