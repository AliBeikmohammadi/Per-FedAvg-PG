"""Adaptation step size, number of agents and batch size (tabular, exact evaluation).

    python scripts/scaling.py                      all settings
    python scripts/scaling.py alpha=50 agents=32   only these settings (new settings are added to an existing result file)

One factor at a time is changed in the setting of random_populations.py with alpha = 20:
  alpha    the adaptation step size,
  agents   the number of training agents per seed (32 unseen agents in all cases),
  batch    the number of trajectories per agent and local step.
The step size beta and the number tau of local steps per round are tuned for every method and setting, separately for
each criterion, the average adapted return on the tuning seeds
  train, new          of the training agents and of the unseen agents after the exact adaptation step,
  train_50, new_50    the same if the adaptation step is estimated from 50 trajectories,
  train_10, new_10    the same if it is estimated from 10 trajectories (only for alpha = 20).
"""
from common import np, options, parallel, paired, protocol, result_file, save, select
from per_fedavg_pg.populations import random_population

FAMILIES, METHODS = ['reward', 'transitions', 'all'], ['fedavg', 'fo', 'exact', 'lvc']
CRITERIA = ['train', 'new', 'train_50', 'new_50', 'train_10', 'new_10']
ALPHAS = [5, 10, 20, 50, 100, 200]
BASE = dict(alpha=20, agents=8, batch=30)
STEP_SIZES = [0.001, 0.003] + protocol.STEP_SIZES                     # small steps for large alpha and for unseen agents, who can be better off without training
SETTINGS = {**{f'alpha={a}': {**BASE, 'alpha': a} for a in ALPHAS}, **{f'agents={n}': {**BASE, 'agents': n} for n in [4, 16, 32]},
            **{f'batch={m}': {**BASE, 'batch': m} for m in [90, 300]}}


def criteria(alpha):
    return CRITERIA if alpha == BASE['alpha'] else CRITERIA[:4]


def returns(population, new, theta, alpha, seed, draws):
    """Adapted returns of the training agents and of the unseen agents for every criterion."""
    out = [protocol.adapted_returns(p, theta, alpha)[1] for p in (population, new)]
    out += [protocol.adapted_returns_sampled(p, theta, alpha, m, 7 + seed, draws * (2 if m == 10 and draws < 20 else 1)) for m in (50, 10) for p in (population, new) if f'train_{m}' in criteria(alpha)]
    return dict(zip(CRITERIA, out))


def tune(job):
    """Mean adapted return on the tuning seeds: adaptation step size x criterion."""
    family, method, alphas, n, trajectories, beta, tau = job
    out = np.full((len(protocol.TUNING_SEEDS), len(alphas), len(CRITERIA)), np.nan)
    for s, seed in enumerate(protocol.TUNING_SEEDS):
        population, new = random_population(family, seed, n)
        theta = protocol.final_policy(population, method, alphas[0], beta, tau, seed, trajectories)
        for a, alpha in enumerate(alphas):
            x = [y.mean() for y in returns(population, new, theta, alpha, seed, 5).values()]
            out[s, a, :len(x)] = x
    return out.mean(0)


def evaluate(job):
    """Adapted returns of all agents on the evaluation seeds, and the optimal returns."""
    family, method, alpha, n, trajectories, beta, tau = job
    out = {key: [] for key in (*criteria(alpha), 'optimum', 'new_optimum')}
    for seed in protocol.SEEDS:
        population, new = random_population(family, seed, n)
        theta = np.zeros((25, 4)) if method == 'none' else protocol.final_policy(population, method, alpha, beta, tau, seed, trajectories)
        for key, x in returns(population, new, theta, alpha, seed, 20).items():
            out[key].append(x)
        out['optimum'].append([population.optimum(i) for i in range(population.n)])
        out['new_optimum'].append([new.optimum(i) for i in range(new.n)])
    return {key: np.array(x) for key, x in out.items()}


if __name__ == '__main__':
    names, taus = options.selection or list(SETTINGS), protocol.LOCAL_STEPS
    # the training of FedAvg-PG does not depend on alpha: one run serves all adaptation step sizes
    trained = lambda m, s: tuple(ALPHAS) if m == 'fedavg' and (s['agents'], s['batch']) == (BASE['agents'], BASE['batch']) else (s['alpha'],)
    key = lambda f, m, s, b, t: (f, m, trained(m, s), s['agents'], s['batch'], b, t)
    T = parallel(tune, [key(f, m, SETTINGS[x], b, t) for x in names for f in FAMILIES for m in METHODS for b in STEP_SIZES for t in taus], 2)
    best, scores = {}, {}
    for x in names:
        s = SETTINGS[x]
        for f in FAMILIES:
            best[(x, f, 'none', 'any')] = (f, 'none', s['alpha'], s['agents'], 30, 0.0, 1)
            for m in METHODS:
                a = trained(m, s).index(s['alpha'])
                for c, criterion in enumerate(criteria(s['alpha'])):
                    score = lambda b, t: T[key(f, m, s, b, t)][a, c]
                    best[(x, f, m, criterion)] = (f, m, s['alpha'], s['agents'], s['batch'], *select(score, STEP_SIZES, taus))
                    scores[(x, f, m, criterion)] = [[score(b, t) for b in STEP_SIZES] for t in taus]
    E, path = parallel(evaluate, best.values()), result_file('scaling')
    data = {k: v for k, v in np.load(path).items() if k != 'config'} if path.exists() and options.selection else {}
    for (x, f, m, criterion), job in best.items():
        name = f'{x}/{f}/{m}/{criterion}'
        data.update({f'{name}/{k}': v for k, v in E[job].items() if m == 'none' or k == criterion}, **{f'{name}/setting': np.array(job[5:])})
        if m != 'none':
            data[f'{name}/tuning'] = np.array(scores[(x, f, m, criterion)])
    save('scaling', dict(base=BASE, settings=list(SETTINGS), steps=protocol.STEPS, taus=taus, betas=STEP_SIZES), **data)
    for x in names:
        print(f'== {x}')
        for f in FAMILIES:
            for c in criteria(SETTINGS[x]['alpha']):
                get, tuned = lambda m: data[f'{x}/{f}/{m}/{c}/{c}'].mean(1), lambda m: data[f'{x}/{f}/{m}/{c}/setting']
                print(f'  {f:11s} {c:8s} untrained {data[f"{x}/{f}/none/any/{c}"].mean():.2f}', *(
                    f'| {m} {get(m).mean():.2f} ({paired(get(m), get("fedavg"))}) beta {tuned(m)[0]:g} tau {tuned(m)[1]:g}' for m in METHODS))
