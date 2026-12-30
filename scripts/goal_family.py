"""Goal family (tabular, exact evaluation): the comparison for different adaptation step sizes, different tuning and larger batches.

    python scripts/goal_family.py                  everything
    python scripts/goal_family.py alpha batch=90   only these parts (new parts are added to an existing result file)

Eight agents have goals in the corners and at the edge midpoints of the grid. The part alpha compares three settings:
  common   beta = 0.3 and tau = 5 for all methods
  beta     tau = 5 for all methods, and beta tuned for every method and alpha
  both     beta and tau tuned for every method and alpha
The parts batch=90 and batch=300 use so many trajectories per local step instead of 30, with alpha = 20 and tuned beta and tau.
"""
from common import np, options, parallel, paired, protocol, result_file, save, select
from per_fedavg_pg.populations import goal_family

ALPHAS, COMMON, METHODS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0], (0.3, protocol.TAU), ['fedavg', 'fo', 'exact', 'lvc']


def run(job):
    """Adapted returns: alpha x seed x agent (FedAvg-PG is trained once for all alphas)."""
    method, alpha, beta, tau, seeds, *trajectories = job
    population, alphas = goal_family(), ALPHAS if method == 'fedavg' else [alpha]
    out = np.zeros((len(alphas), len(seeds), population.n))
    for i, seed in enumerate(seeds):
        theta = protocol.final_policy(population, method, alpha, beta, tau, seed, *trajectories)
        for a, x in enumerate(alphas):
            out[a, i] = protocol.adapted_returns(population, theta, x)[1]
    return out


def adaptation_step_sizes():
    """All adaptation step sizes and the three kinds of tuning."""
    tuning, seeds, betas, taus = tuple(protocol.TUNING_SEEDS), tuple(protocol.SEEDS), protocol.STEP_SIZES, protocol.LOCAL_STEPS
    own = lambda m, a: 0.0 if m == 'fedavg' else a
    pick = lambda R, m, a, b, t, s: R[(m, own(m, a), b, t, s)][ALPHAS.index(a) if m == 'fedavg' else 0]
    T = parallel(run, [(m, own(m, a), b, t, tuning) for m in METHODS for a in ALPHAS for b in betas for t in taus], 2)
    settings, cells = {}, {}
    for m in METHODS:
        for a in ALPHAS:
            score = lambda b, t: pick(T, m, a, b, t, tuning).mean()
            settings[(m, a)] = dict(common=COMMON, beta=select(score, betas, [protocol.TAU]), both=select(score, betas, taus))
            cells[(m, a)] = [select(score, betas, [t]) for t in taus]
    E = parallel(run, [(m, own(m, a), *x, seeds) for m in METHODS for a in ALPHAS for x in (*settings[(m, a)].values(), *cells[(m, a)])])
    data = {'optimum': np.mean([goal_family().optimum(i) for i in range(8)])}
    for (m, a), chosen in settings.items():
        data.update({f'{m}/{a:g}/{name}': pick(E, m, a, *x, seeds) for name, x in chosen.items()})                         # seed x agent
        data.update({f'{m}/{a:g}/{name}/setting': np.array(x) for name, x in chosen.items()})                              # beta, tau
        data[f'{m}/{a:g}/by_tau'] = np.array([pick(E, m, a, *x, seeds) for x in cells[(m, a)]])                            # tau x seed x agent
        data[f'{m}/{a:g}/beta_by_tau'] = np.array([x[0] for x in cells[(m, a)]])
        data[f'{m}/{a:g}/tuning'] = np.array([[pick(T, m, a, b, t, tuning).mean() for b in betas] for t in taus])
    for name, text in (('common', 'common beta and tau'), ('beta', 'tuned beta'), ('both', 'tuned beta and tau')):
        print(f'{text}: adapted return (difference to FedAvg-PG), alpha = {ALPHAS}')
        for m in METHODS:
            mean = lambda v, a: data[f'{v}/{a:g}/{name}'].mean(1)
            print(f'  {m:7s}', '  '.join(f"{mean(m, a).mean():.2f} ({paired(mean(m, a), mean('fedavg', a))}; {', '.join(f'{x:g}' for x in settings[(m, a)][name])})" for a in ALPHAS))
    for a in ALPHAS:
        print(f'every tau with its best beta, alpha = {a:g}, tau = {taus}')
        for m in METHODS:
            print(f'  {m:7s}', ' '.join(f'{x:.2f}' for x in data[f'{m}/{a:g}/by_tau'].mean((1, 2))))
    return data


def batch(trajectories):
    """alpha = 20 with a larger number of trajectories per local step, beta and tau tuned."""
    tuning, seeds, a = tuple(protocol.TUNING_SEEDS), tuple(protocol.SEEDS), ALPHAS.index(20.0)
    cells = [(b, t) for b in protocol.STEP_SIZES for t in protocol.LOCAL_STEPS]
    index = lambda m: a if m == 'fedavg' else 0
    T, data = parallel(run, [(m, 20.0, *x, tuning, trajectories) for m in METHODS for x in cells], 2), {}
    best = {m: select(lambda b, t: T[(m, 20.0, b, t, tuning, trajectories)][index(m)].mean(), protocol.STEP_SIZES, protocol.LOCAL_STEPS) for m in METHODS}
    E = parallel(run, [(m, 20.0, *best[m], seeds, trajectories) for m in METHODS])
    for m in METHODS:
        data[f'batch={trajectories}/{m}'], data[f'batch={trajectories}/{m}/setting'] = E[(m, 20.0, *best[m], seeds, trajectories)][index(m)], np.array(best[m])
        x, y = data[f'batch={trajectories}/{m}'].mean(1), data[f'batch={trajectories}/fedavg'].mean(1)
        print(f'{trajectories} trajectories, {m:7s} {x.mean():.2f} ({paired(x, y)}; {best[m][0]:g}, {best[m][1]:g})')
    return data


if __name__ == '__main__':
    parts, path = options.selection or ['alpha', *(f'batch={m}' for m in [90, 300])], result_file('goal_family')
    data = {k: v for k, v in np.load(path).items() if k != 'config'} if path.exists() and options.selection else {}
    for part in parts:
        data.update(adaptation_step_sizes() if part == 'alpha' else batch(int(part.split('=')[1])))
    save('goal_family', dict(alphas=ALPHAS, common=COMMON, betas=protocol.STEP_SIZES, taus=protocol.LOCAL_STEPS, steps=protocol.STEPS), **data)
