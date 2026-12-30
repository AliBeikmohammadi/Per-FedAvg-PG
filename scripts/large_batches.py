"""Continuous navigation with ten times as many trajectories (Monte Carlo evaluation).

    python scripts/large_batches.py mlp        neural policy, alpha = 1
    python scripts/large_batches.py linear     log-linear policy, alpha = 100

The comparison of the shared initializations of `navigation.py` with 300 instead of 30 trajectories per local step.
"""
from common import np, options, parallel, paired, protocol, save, select
from per_fedavg_pg.fast import NavigationPolicy
from per_fedavg_pg.populations import random_navigation

KIND = options.selection[0] if options.selection else 'mlp'
POLICY, ALPHA, STEPS = NavigationPolicy(KIND), {'mlp': 1.0, 'linear': 100.0}[KIND], 800
STEP_SIZES = {'mlp': [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0], 'linear': [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]}[KIND]
LOCAL_STEPS = [1, 5, 20, 80]
TUNING_SEEDS, SEEDS = range(100, 103), protocol.SEEDS
METHODS = {'fedavg': ('fedavg', 'plain', (100, 100, 100)), 'fo': ('fo', 'plain', (150, 0, 150)),
           'exact-causal': ('exact', 'causal', (100, 100, 100)), 'exact-lvc': ('exact', 'lvc', (100, 100, 100))}


def evaluate(envs, theta, seed):
    """Return, return after the adaptation step, success rate after the step (rows) of every agent (columns)."""
    rng, out = np.random.default_rng(seed), []
    for env in envs:
        before = POLICY.value(env, theta, 500, rng)[0]
        out.append((before, *POLICY.value(env, theta + ALPHA * POLICY.gradient_estimate(env, theta, 2000, rng), 500, rng)))
    return np.array(out).T


def run(job):
    method, beta, tau, seed = job
    rule, estimate, batches = METHODS[method]
    envs, unseen = random_navigation(seed)
    theta = POLICY.train(envs, rule, STEPS // tau, tau, ALPHA, beta, *batches, seed, estimate)
    return dict(train=evaluate(envs, theta, 999), unseen=evaluate(unseen, theta, 998))


if __name__ == '__main__':
    T = parallel(run, [(m, b, t, s) for m in METHODS for b in STEP_SIZES for t in LOCAL_STEPS for s in TUNING_SEEDS])
    score = lambda m, b, t: np.mean([T[(m, b, t, s)]['train'][1].mean() for s in TUNING_SEEDS])
    best = {m: select(lambda b, t: score(m, b, t), STEP_SIZES, LOCAL_STEPS) for m in METHODS}
    E = parallel(run, [(m, *best[m], s) for m in METHODS for s in SEEDS])
    data = {f'{m}/{g}': np.array([E[(m, *best[m], s)][g] for s in SEEDS]) for m in METHODS for g in ('train', 'unseen')}
    for m in METHODS:
        data[f'{m}/beta'], data[f'{m}/tau'] = best[m]
        data[f'{m}/tuning'] = np.array([[score(m, b, t) for b in STEP_SIZES] for t in LOCAL_STEPS])
    save(f'large_batches_{KIND}', dict(alpha=ALPHA, betas=STEP_SIZES, taus=LOCAL_STEPS, steps=STEPS), **data)
    for m in METHODS:
        stats = lambda v: dict(mean=data[f'{v}/train'][:, 1].mean(1), worst=data[f'{v}/train'][:, 1].min(1), unseen=data[f'{v}/unseen'][:, 1].mean(1))
        print(f'{m:13s} beta {best[m][0]:<4g} tau {best[m][1]:<2d}', ', '.join(f'{k} {x.mean():.2f} ({paired(x, y)})' for (k, x), y in zip(stats(m).items(), stats('fedavg').values())),
              '| best tuning score for every tau:', ' '.join(f'{x:.2f}' for x in data[f'{m}/tuning'].max(1)))
