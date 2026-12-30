"""Trajectories for the Hessian estimate (neural policy, Monte Carlo evaluation).

Navigation to six goals on an arc (150 rounds, tau = 5, alpha = 1, m_in = m_out = 10). The script measures the
adapted return of the exact variant for different batches m_h and for three estimates of the policy Hessian, with
the first-order variant and FedAvg-PG as references. The outer step size is tuned for every cell on separate seeds.

    python scripts/curvature.py                 all cells (the cells with m_h >= 300 take most of the time)
    python scripts/curvature.py 10 30 100       only these values of m_h (0: the two references)

New cells are added to an existing result file.
"""
from common import np, options, parallel, protocol, result_file, save, standard_error
from per_fedavg_pg.fast import NavigationPolicy
from per_fedavg_pg.populations import arc

ESTIMATES, BATCHES, SEEDS, ALPHA, ROUNDS = ['plain', 'causal', 'lvc'], [10, 30, 100, 300, 1000], range(10), 1.0, 150
CELLS = [('exact', e, m) for m in reversed(BATCHES) for e in ESTIMATES] + [('fo', 'plain', 0), ('fedavg', 'plain', 10)]
POLICY = NavigationPolicy('mlp')


def tuning(cell):
    """Grid and seeds. The expensive cells have a shorter grid and fewer seeds, and their best step sizes lie inside it."""
    return ([0.05, 0.1, 0.2, 0.5], range(100, 103)) if cell[2] >= 300 else ([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0], range(100, 106))


def run(job):
    """Mean return on the training goals after an adaptation step that is estimated from 2000 trajectories."""
    rule, estimate, m_h, beta, seed = job
    envs, _ = arc()
    batches = (10, m_h, 10) if rule == 'exact' else protocol.BATCHES[rule]
    theta = POLICY.train(envs, rule, ROUNDS, protocol.TAU, ALPHA, beta, *batches, seed, estimate)
    rng = np.random.default_rng(123456)
    return np.mean([POLICY.value(e, theta + ALPHA * POLICY.gradient_estimate(e, theta, 2000, rng), 1000, rng)[0] for e in envs])


if __name__ == '__main__':
    selected = [int(x) for x in options.selection]
    cells = [c for c in CELLS if not selected or (c[2] if c[0] == 'exact' else 0) in selected]
    T = parallel(run, [(*c, b, s) for c in cells for b in tuning(c)[0] for s in tuning(c)[1]])
    best = {c: max(tuning(c)[0], key=lambda b: np.mean([T[(*c, b, s)] for s in tuning(c)[1]])) for c in cells}
    E = parallel(run, [(*c, best[c], s) for c in cells for s in SEEDS])
    path = result_file('curvature')
    data = {k: v for k, v in np.load(path).items() if k != 'config'} if path.exists() else {}
    for c in cells:
        name, x = '/'.join(map(str, c)), np.array([E[(*c, best[c], s)] for s in SEEDS])
        data[name], data[f'{name}/beta'], data[f'{name}/grid'] = x, best[c], tuning(c)[0]
        data[f'{name}/tuning'] = np.array([[T[(*c, b, s)] for s in tuning(c)[1]] for b in tuning(c)[0]])                # step size x seed
        print(f'{name:18s} beta {best[c]:<5g} adapted return {x.mean():.2f}±{standard_error(x):.2f}, on the tuning seeds:',
              ' '.join(f'{b:g}: {y:.2f}' for b, y in zip(tuning(c)[0], data[f'{name}/tuning'].mean(1))))
    save('curvature', dict(estimates=ESTIMATES, m_h=BATCHES, alpha=ALPHA, rounds=ROUNDS), **data)
