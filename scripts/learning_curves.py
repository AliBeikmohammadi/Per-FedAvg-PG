"""Learning curves on the random populations (tabular, exact evaluation).

Adapted return, return before the adaptation step and squared norm of the meta-gradient during training, with the
step sizes and the numbers of local steps per round that random_populations.py selected. The script reads them from
its result file.
"""
from common import ROOT, np, options, parallel, protocol, save
from per_fedavg_pg.populations import random_population

FAMILIES, METHODS, ALPHAS = ['reward', 'transitions', 'all'], ['fedavg', 'fo', 'exact', 'lvc'], [5.0, 20.0]
CHECKPOINTS = [5, 10, 20, 50, 100, 200, 400, 600, 800, 1000, 1200, 1400, 1600]                       # local steps


def rounds(tau):
    """Rounds after which the policies are evaluated: the first server iterates at or after the checkpoints."""
    return sorted({-(-s // tau) for s in CHECKPOINTS})


def run(job):
    """Checkpoint x (return before the step, adapted return, |grad F|^2)."""
    family, method, alpha, beta, tau, seed = job
    population, out = random_population(family, seed)[0], []
    for theta in protocol.train(population, method, alpha, beta, seed, rounds(tau), tau).values():
        before, after = protocol.adapted_returns(population, theta, alpha)
        out.append((before.mean(), after.mean(), protocol.stationarity(population, theta, alpha)[0]))
    return out


if __name__ == '__main__':
    folder = options.out if (options.out / 'random_populations.npz').exists() else ROOT / 'results'
    tuned = np.load(folder / 'random_populations.npz')
    setting = lambda f, m, a: (float(tuned[f'{f}/{m}/{a:g}/beta'][0]), int(tuned[f'{f}/{m}/{a:g}/tau']))
    R, data = parallel(run, [(f, m, a, *setting(f, m, a), s) for f in FAMILIES for m in METHODS for a in ALPHAS for s in protocol.SEEDS], 2), {}
    for f in FAMILIES:
        for m in METHODS:
            for a in ALPHAS:
                data[f'{f}/{m}/{a:g}'] = np.array([R[(f, m, a, *setting(f, m, a), s)] for s in protocol.SEEDS])
                data[f'{f}/{m}/{a:g}/rounds'], data[f'{f}/{m}/{a:g}/tau'] = rounds(setting(f, m, a)[1]), setting(f, m, a)[1]
    save('learning_curves', dict(alphas=ALPHAS), **data)
    for name, x in data.items():
        if x is not None and np.ndim(x) == 3:
            print(f"{name:22s} tau {data[name + '/tau']:3d}, local steps", ' '.join(f"{k * data[name + '/tau']}" for k in data[name + '/rounds']))
            print('   adapted return  ', ' '.join(f'{y:.2f}' for y in x[:, :, 1].mean(0)), '| 1000 |grad F|^2', ' '.join(f'{1e3 * y:.1f}' for y in x[:, :, 2].mean(0)))
