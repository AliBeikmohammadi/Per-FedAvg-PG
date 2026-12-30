"""Training without sampling noise (tabular): the residual meta-gradient of the first-order variant.

Every estimate is replaced by its exact value and every round has one local step, so the exact variant is
gradient ascent on F. The script records |grad F| along the rounds for random populations that differ in all three
components, for the exact and the first-order variant and for FedAvg-PG.
"""
from common import np, parallel, protocol, save
from per_fedavg_pg.populations import random_population

RULES, ALPHAS, BETA = ['exact', 'fo', 'fedavg'], [0.5, 1.0, 2.0, 5.0], 1.0
CHECKPOINTS = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]


def run(job):
    rule, alpha, seed = job
    population, theta, out = random_population('all', seed)[0], np.zeros((25, 4)), []
    for k in range(1, CHECKPOINTS[-1] + 1):
        population.round_exact(theta, rule, alpha, BETA, 1)
        if k in CHECKPOINTS:
            out.append(np.sqrt(protocol.stationarity(population, theta, alpha)[0]))
    return out


if __name__ == '__main__':
    R = parallel(run, [(r, a, s) for r in RULES for a in ALPHAS for s in protocol.SEEDS])
    X = np.array([[[R[(r, a, s)] for s in protocol.SEEDS] for a in ALPHAS] for r in RULES])
    save('stationarity', dict(beta=BETA), X=X, rules=RULES, alpha=ALPHAS, rounds=CHECKPOINTS)
    print('median of |grad F| after', CHECKPOINTS, 'rounds')
    for i, r in enumerate(RULES):
        for j, a in enumerate(ALPHAS):
            print(f'  {r:6s} alpha = {a:3g}', ' '.join(f'{x:.1e}' for x in np.median(X[i, j], 0)))
