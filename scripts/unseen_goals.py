"""Unseen agents from a narrow task family (neural policy, Monte Carlo evaluation).

Six training goals lie on an arc and three unseen goals between them. The script measures the return and the
success rate on the unseen goals after one adaptation step that is estimated from m trajectories (m = 0: no
adaptation). The step size and the number of local steps per round are tuned for the return on the training goals.
'scratch' trains every unseen agent alone from the untrained network with the same total number of trajectories
(batches of 20), and its step size is tuned on the unseen goals.
"""
from common import np, parallel, paired, protocol, save, select
from per_fedavg_pg.fast import NavigationPolicy
from per_fedavg_pg.populations import arc

POLICY, ALPHA, STEPS, BUDGETS = NavigationPolicy('mlp'), 1.0, 800, [0, 20, 50, 100, 200, 500]
METHODS = {'fedavg': ('fedavg', 'plain'), 'fo': ('fo', 'plain'), 'lvc': ('exact', 'lvc')}
STEP_SIZES, SCRATCH_STEP_SIZES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0], [0.2, 0.5, 1.0, 2.0]
LOCAL_STEPS = [1, 5, 20, 80]


def run(job):
    """Array budget x (return, success rate), or the average return on the training goals for the tuning."""
    task, method, beta, tau, seed = job
    envs, unseen = arc()
    out = np.zeros((len(BUDGETS), 2))
    if method == 'scratch':
        for g, env in enumerate(unseen):
            rng, theta, used = np.random.default_rng([seed, g]), POLICY.init(), 0
            for j, budget in enumerate(BUDGETS):
                while used < budget:
                    m = min(20, budget - used)
                    theta = theta + beta * POLICY.gradient_estimate(env, theta, m, rng)
                    used += m
                out[j] += np.array(POLICY.value(env, theta, 1000, np.random.default_rng([99, g]))) / len(unseen)
        return out
    rule, estimate = METHODS[method]
    theta = POLICY.train(envs, rule, STEPS // tau, tau, ALPHA, beta, *protocol.BATCHES[rule], seed, estimate)
    if task == 'tune':
        rng = np.random.default_rng(999)
        return np.mean([POLICY.value(e, theta + ALPHA * POLICY.gradient_estimate(e, theta, 2000, rng), 500, rng)[0] for e in envs])
    rng = np.random.default_rng(7 + seed)
    for j, m in enumerate(BUDGETS):
        for g, env in enumerate(unseen):
            adapted = theta + ALPHA * POLICY.gradient_estimate(env, theta, m, rng) if m else theta
            out[j] += np.array(POLICY.value(env, adapted, 1000, np.random.default_rng([99, g]))) / len(unseen)
    return out


if __name__ == '__main__':
    grids = {m: (STEP_SIZES, LOCAL_STEPS) for m in METHODS} | {'scratch': (SCRATCH_STEP_SIZES, [1])}
    T = parallel(run, [('tune', m, b, t, s) for m, (betas, taus) in grids.items() for b in betas for t in taus for s in protocol.TUNING_SEEDS])
    score = lambda m, b, t: np.mean([np.mean(T[('tune', m, b, t, s)][:, 0] if m == 'scratch' else T[('tune', m, b, t, s)]) for s in protocol.TUNING_SEEDS])
    best = {m: select(lambda b, t: score(m, b, t), *grids[m]) for m in grids}
    E = parallel(run, [('evaluate', m, *x, s) for m, x in best.items() for s in protocol.SEEDS])
    data = {m: np.array([E[('evaluate', m, *x, s)] for s in protocol.SEEDS]) for m, x in best.items()}                 # seed x budget x (return, success)
    data.update({f'{m}/tuning': np.array([[score(m, b, t) for b in grids[m][0]] for t in grids[m][1]]) for m in grids})
    save('unseen_goals', dict(alpha=ALPHA, steps=STEPS, betas=STEP_SIZES, taus=LOCAL_STEPS, scratch_betas=SCRATCH_STEP_SIZES, best=best), budgets=BUDGETS, **data)
    for q, name in enumerate(('return', 'success rate')):
        print(f'{name} after adaptation from {BUDGETS} trajectories')
        for m in best:
            x = data[m]
            print(f'  {m:8s} beta {best[m][0]:<5g} tau {best[m][1]:<2d}', ' '.join(f"{x[:, j, q].mean():.2f} ({paired(x[:, j, q], data['fedavg'][:, j, q])})" for j in range(len(BUDGETS))))
