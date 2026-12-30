"""Random populations (tabular, exact evaluation): training agents, unseen agents and other methods.

    python scripts/random_populations.py              all four families
    python scripts/random_populations.py reward       only this family (new families are added to an existing result file)

Every seed draws eight training agents and 32 unseen agents from one of four families, in which only the
initial distribution, only the reward, only the transitions, or all three differ. The methods are
  exact, lvc, plain, fo, fedavg   a shared initialization and one adaptation step (see protocol.py)
  mixing, local                   individual policies for the training agents (see baselines.py).
                                  An unseen agent receives the global policy of the mixture.
  none                            the untrained uniform policy
The step size beta and the number tau of local steps per round are tuned together. For the methods with a shared
initialization, the script also evaluates every tau with the step size that is best for this tau.
"""
from common import np, options, parallel, paired, protocol, result_file, save, select
from per_fedavg_pg import baselines
from per_fedavg_pg.populations import FAMILIES, random_population

ALPHAS, WEIGHT_STEPS = [2.0, 5.0, 10.0, 20.0], [0.001, 0.01, 0.1, 1.0]
SHARED = ['exact', 'lvc', 'plain', 'fo', 'fedavg']


def deployed(population, policies):
    """Exact returns of agents with individual policies."""
    return np.array([population.exact(i, policies[i])[0] for i in range(population.n)])


def tune(job):
    """Mean adapted return on the tuning seeds (for FedAvg-PG, whose training does not depend on alpha, one value for every alpha)."""
    family, method, alpha, beta, tau, beta_lam = job
    out = []
    for seed in protocol.TUNING_SEEDS:
        population, _ = random_population(family, seed)
        if method == 'mixing':
            out.append([deployed(population, baselines.tabular_mixing(population, beta, beta_lam, tau, seed)[1]).mean()])
        elif method == 'local':
            out.append([deployed(population, baselines.tabular_local(population, beta, seed)).mean()])
        else:
            theta = protocol.final_policy(population, method, alpha, beta, tau, seed)
            out.append([protocol.adapted_returns(population, theta, a)[1].mean() for a in (ALPHAS if method == 'fedavg' else [alpha])])
    return np.mean(out, 0)


def evaluate(job):
    family, method, alpha, beta, tau, beta_lam = job
    n = len(protocol.SEEDS)
    out = {key: np.zeros((n, 8)) for key in ('before', 'after', 'after_50', 'optimum')}
    unseen = np.zeros((n, 2, 32))                                               # before and after the adaptation step
    for s, seed in enumerate(protocol.SEEDS):
        population, new = random_population(family, seed)
        out['optimum'][s] = [population.optimum(i) for i in range(8)]
        if method in ('mixing', 'local'):
            if method == 'mixing':
                w, own = baselines.tabular_mixing(population, beta, beta_lam, tau, seed)
                unseen[s] = protocol.adapted_returns(new, w, alpha)
            else:
                own = baselines.tabular_local(population, beta, seed)
            out['before'][s] = deployed(population, own)
            out['after'][s] = deployed(population, [own[i] + alpha * population.exact(i, own[i])[1] for i in range(8)])
        else:
            theta = np.zeros((25, 4)) if method == 'none' else protocol.final_policy(population, method, alpha, beta, tau, seed)
            out['before'][s], out['after'][s] = protocol.adapted_returns(population, theta, alpha)
            out['after_50'][s] = protocol.adapted_returns_sampled(population, theta, alpha, 50, 7 + seed)
            unseen[s] = protocol.adapted_returns(new, theta, alpha)
    return {**out, 'unseen': unseen}


if __name__ == '__main__':
    families, betas, taus = options.selection or FAMILIES, protocol.STEP_SIZES, protocol.LOCAL_STEPS
    own = lambda m, a: 0.0 if m == 'fedavg' else a
    jobs = [(f, m, own(m, a), b, t, 0.0) for f in families for m in SHARED for a in ALPHAS for b in betas for t in taus]
    jobs += [(f, 'mixing', 0.0, b, t, c) for f in families for b in betas for t in taus for c in WEIGHT_STEPS]
    jobs += [(f, 'local', 0.0, b, 1, 0.0) for f in families for b in betas]
    T, best, cells, scores = parallel(tune, jobs, 4), {}, {}, {}
    for f in families:
        for j, a in enumerate(ALPHAS):
            for m in SHARED:
                score = lambda b, t: T[(f, m, own(m, a), b, t, 0.0)][j if m == 'fedavg' else 0]
                scores[(f, m, a)] = [[score(b, t) for b in betas] for t in taus]
                cells.update({(f, m, a, t): (f, m, a, select(score, betas, [t])[0], t, 0.0) for t in taus})
                best[(f, m, a)] = (f, m, a, *select(score, betas, taus), 0.0)
            score = lambda b, t, c: T[(f, 'mixing', 0.0, b, t, c)][0]
            scores[(f, 'mixing', a)] = [[[score(b, t, c) for c in WEIGHT_STEPS] for b in betas] for t in taus]
            best[(f, 'mixing', a)] = (f, 'mixing', a, *select(score, betas, taus, WEIGHT_STEPS))
            best[(f, 'local', a)] = (f, 'local', a, select(lambda b: T[(f, 'local', 0.0, b, 1, 0.0)][0], betas)[0], 1, 0.0)
            best[(f, 'none', a)] = (f, 'none', a, 0.0, 1, 0.0)
    E, path = parallel(evaluate, [*cells.values(), *best.values()]), result_file('random_populations')
    data = {k: v for k, v in np.load(path).items() if k != 'config'} if path.exists() and options.selection else {}
    for (f, m, a), job in best.items():
        name = f'{f}/{m}/{a:g}'
        data.update({f'{name}/{key}': x for key, x in E[job].items()}, **{f'{name}/beta': np.array([job[3], job[5]]), f'{name}/tau': job[4]})
        if m in SHARED:
            by_tau = [E[cells[(f, m, a, t)]] for t in taus]                                                                # tau x seed x (mean, worst, unseen)
            data[f'{name}/by_tau'] = np.array([np.stack([x['after'].mean(1), x['after'].min(1), x['unseen'][:, 1].mean(1)], 1) for x in by_tau])
            data[f'{name}/beta_by_tau'] = np.array([cells[(f, m, a, t)][3] for t in taus])
        if (f, m, a) in scores:
            data[f'{name}/tuning'] = np.array(scores[(f, m, a)])
    save('random_populations', dict(alphas=ALPHAS, betas=betas, taus=taus, weight_steps=WEIGHT_STEPS, steps=protocol.STEPS), **data)
    for f in families:
        for a in ALPHAS:
            get = lambda m, key: data[f'{f}/{m}/{a:g}/{key}']
            print(f"== {f}, alpha = {a:g}, optimum {get('none', 'optimum').mean():.2f}")
            for m in ('none', 'fedavg', 'fo', 'plain', 'exact', 'lvc', 'mixing', 'local'):
                stats = lambda v: dict(mean=get(v, 'after').mean(1), worst=get(v, 'after').min(1), unseen=get(v, 'unseen')[:, 1].mean(1))
                print(f"  {m:7s} tau {int(get(m, 'tau')):3d}, beta {get(m, 'beta')[0]:<4g} before {get(m, 'before').mean():.2f} after", ', '.join(
                    f'{key} {x.mean():.2f} ({paired(x, y)})' for (key, x), y in zip(stats(m).items(), stats('fedavg').values())))
                if m in SHARED:
                    print('          mean for every tau:', ' '.join(f'{t}: {x:.2f}' for t, x in zip(taus, get(m, 'by_tau')[:, :, 0].mean(1))))
