"""Random populations with function approximation (continuous navigation, Monte Carlo evaluation).

    python scripts/navigation.py mlp        neural policy
    python scripts/navigation.py linear     log-linear policy

Every seed draws eight training agents and eight unseen agents with random goals (reward) and headings
(transitions). Besides the methods with a shared initialization there are three methods that give every training
agent an individual policy (see baselines.py). An unseen agent receives the global policy of the mixture, or the
shared layer with the initial head. The step size beta and the number tau of local steps per round are tuned
together. The adaptation step at evaluation is estimated from 2000 trajectories, and for unseen agents also from 200.
"""
from common import np, options, parallel, paired, protocol, save, select
from per_fedavg_pg import baselines
from per_fedavg_pg.fast import NavigationPolicy
from per_fedavg_pg.populations import random_navigation

KIND = options.selection[0] if options.selection else 'mlp'
POLICY = NavigationPolicy(KIND)
ALPHAS = {'mlp': [0.5, 1.0, 2.0], 'linear': [50.0, 100.0, 200.0]}[KIND]
STEP_SIZES = {'mlp': [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0], 'linear': [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]}[KIND]
LOCAL_STEPS, WEIGHT_STEPS = [1, 5, 20, 80], [0.001, 0.01, 0.1, 1.0]
SHARED = [('exact', 'lvc'), ('exact', 'causal'), ('fo', 'plain'), ('fedavg', 'plain')]
OWN = [('shared', ''), ('mixing', ''), ('local', '')] if KIND == 'mlp' else [('mixing', ''), ('local', '')]     # the features of the log-linear policy are fixed
STEPS, TUNING_SEEDS, SEEDS = 800, range(100, 104), protocol.SEEDS


def evaluate(envs, policies, alpha, m, seed):
    """Return, return after the adaptation step, success rate after the step (rows) of every agent (columns)."""
    rng, out = np.random.default_rng(seed), []
    for env, theta in zip(envs, policies):
        before = POLICY.value(env, theta, 500, rng)[0]
        out.append((before, *POLICY.value(env, theta + alpha * POLICY.gradient_estimate(env, theta, m, rng), 500, rng)))
    return np.array(out).T


def run(job):
    """Train on the population of a seed. For the tuning return the average return of the training agents after the
    adaptation step (before it if the agents have individual policies), otherwise the full evaluation."""
    method, estimate, alpha, beta, tau, beta_lam, seed, full = job
    envs, unseen = random_navigation(seed)
    same = lambda theta, group: [theta] * len(group)
    if method == 'shared':
        theta, own = baselines.network_shared(POLICY, envs, beta, tau, seed, STEPS // tau)
    elif method == 'mixing':
        theta, own = baselines.network_mixing(POLICY, envs, beta, beta_lam, tau, seed, STEPS // tau)
    elif method == 'local':
        theta, own = POLICY.init(), baselines.network_local(POLICY, envs, beta, seed, STEPS)
    else:
        theta = POLICY.init() if method == 'none' else \
            POLICY.train(envs, method, STEPS // tau, tau, alpha, beta, *protocol.BATCHES[method], seed, estimate)
        own = same(theta, envs)
    alphas = [alpha] if method in ('exact', 'fo') else ALPHAS
    if not full:
        return [evaluate(envs, own, a, 2000, 999)[0 if method in ('shared', 'mixing', 'local') else 1].mean() for a in alphas]
    return {a: dict(train=evaluate(envs, own, a, 2000, 999), unseen=evaluate(unseen, same(theta, unseen), a, 2000, 998),
                    unseen_200=evaluate(unseen, same(theta, unseen), a, 200, 997)) for a in alphas}


if __name__ == '__main__':
    trained = lambda m, a: a if m in ('exact', 'fo') else 0.0                       # alpha in the training
    grids = lambda m: (STEP_SIZES, [1] if m == 'local' else LOCAL_STEPS, WEIGHT_STEPS if m == 'mixing' else [0.0])
    jobs = [(m, e, trained(m, a), b, t, c, s, False) for m, e in SHARED + OWN for a in ALPHAS for b in grids(m)[0] for t in grids(m)[1] for c in grids(m)[2] for s in TUNING_SEEDS]
    T, best, scores = parallel(run, jobs), {}, {}
    for m, e in SHARED + OWN:
        for j, a in enumerate(ALPHAS):
            score = lambda b, t, c: np.mean([T[(m, e, trained(m, a), b, t, c, s, False)][j if (m, e) == ('fedavg', 'plain') else 0] for s in TUNING_SEEDS])
            best[(m, e, a)] = (m, e, trained(m, a), *select(score, *grids(m)))
            scores[(m, e, a)] = np.array([[[score(b, t, c) for c in grids(m)[2]] for b in grids(m)[0]] for t in grids(m)[1]])
    for a in ALPHAS:
        best[('none', '', a)] = ('none', '', 0.0, 0.0, 1, 0.0)
    E, data = parallel(run, [(*c, s, True) for c in best.values() for s in SEEDS]), {}
    for (m, e, a), c in best.items():
        name = f"{m}{'-' + e if m == 'exact' else ''}/{a:g}"
        for group in ('train', 'unseen', 'unseen_200'):
            data[f'{name}/{group}'] = np.array([E[(*c, s, True)][a][group] for s in SEEDS])                           # seed x statistic x agent
        data[f'{name}/beta'], data[f'{name}/tau'] = np.array([c[3], c[5]]), c[4]
        if (m, e, a) in scores:
            data[f'{name}/tuning'] = scores[(m, e, a)]                                                                # tau x beta x weight step
    save(f'navigation_{KIND}', dict(alphas=ALPHAS, betas=STEP_SIZES, taus=LOCAL_STEPS, weight_steps=WEIGHT_STEPS, steps=STEPS), **data)
    for a in ALPHAS:
        print(f'== {KIND}, alpha = {a:g}')
        for m, e in [('none', '')] + SHARED[::-1] + OWN:
            name, row = f"{m}{'-' + e if m == 'exact' else ''}", 0 if (m, e) in OWN else 1
            stats = lambda v, r: dict(mean=data[f'{v}/{a:g}/train'][:, r].mean(1), worst=data[f'{v}/{a:g}/train'][:, r].min(1),
                                      unseen=data[f'{v}/{a:g}/unseen'][:, 1].mean(1), unseen_200=data[f'{v}/{a:g}/unseen_200'][:, 1].mean(1))
            print(f"  {name:13s} tau {data[f'{name}/{a:g}/tau']:2d}, beta {data[f'{name}/{a:g}/beta'][0]:<5g}", ', '.join(
                f'{k} {x.mean():.2f} ({paired(x, y)})' for (k, x), y in zip(stats(name, row).items(), stats('fedavg', 1).values())))
            if m != 'none':
                print('                best tuning score for every tau:', ' '.join(f'{x:.2f}' for x in data[f'{name}/{a:g}/tuning'].max((1, 2))))
