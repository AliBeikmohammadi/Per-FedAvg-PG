"""Bias and noise of the estimates of the policy Hessian (tabular), and Hessian norms along training.

Part 1 compares the estimates of H v with the exact product, for v = grad J_i(theta_i^+), the vector that the
meta-gradient multiplies, and batches of m_h = 10 trajectories. The populations differ in all components. The
policies are the uniform policy and those that the exact variant (alpha = 20, beta = 1) reaches after 20 and 320
rounds. Errors are relative to the root mean square of the exact product.

Part 2 records the largest spectral norm of the Hessians of J_i along the tuned training runs. It
reads the tuned step sizes and numbers of local steps from the result files of goal_family.py and
random_populations.py.
"""
from common import ROOT, np, options, parallel, protocol, save
from per_fedavg_pg.populations import goal_family, random_population

ESTIMATES, ROUNDS, DRAWS, M, ALPHA, BETA, POPULATIONS = ['plain', 'causal', 'lvc'], [0, 20, 320], 20000, 10, 20.0, 1.0, range(5)
FAMILIES, RULES, ALPHAS, CHECKPOINTS = ['goal family', 'reward', 'transitions', 'all'], ['fedavg', 'exact', 'lvc'], [2.0, 20.0], [5, 25, 100, 400, 1600]


def errors(job):
    """Mean over the agents of: squared bias, variance (both of the estimate of H v), |H v|^2, for every estimate."""
    seed, rounds = job
    population, rng = random_population('all', seed)[0], np.random.default_rng([seed, rounds])
    theta = protocol.train(population, 'exact', ALPHA, BETA, seed, [rounds])[rounds] if rounds else np.zeros((25, 4))
    out = np.zeros((len(ESTIMATES), 3))
    for i in range(population.n):
        v = population.exact(i, theta + ALPHA * population.exact(i, theta)[1])[1]
        product = population.exact_hessian_product(i, theta, v)
        for e, estimate in enumerate(ESTIMATES):
            mean, square = np.zeros_like(product), 0.0
            for _ in range(DRAWS):
                x = population.hessian_estimate(i, theta, v, M, rng.random(population.uniforms(M)), estimate)
                mean += x / DRAWS
                square += (x * x).sum() / DRAWS
            variance = (square - (mean * mean).sum()) * DRAWS / (DRAWS - 1)
            out[e] += np.array([((mean - product) ** 2).sum() - variance / DRAWS, variance, (product * product).sum()]) / population.n
    return out


def largest_norm(job):
    family, rule, alpha, beta, tau, seed = job
    population = goal_family() if family == 'goal family' else random_population(family, seed)[0]
    rounds = sorted({-(-s // tau) for s in CHECKPOINTS})                         # the first server iterates at or after the checkpoints (local steps)
    policies = protocol.train(population, rule, alpha, beta, seed, rounds, tau).values()
    return max(protocol.hessian_norm(population, i, theta) for theta in policies for i in range(population.n))


if __name__ == '__main__':
    folder = options.out if (options.out / 'random_populations.npz').exists() else ROOT / 'results'
    goal, random = np.load(folder / 'goal_family.npz'), np.load(folder / 'random_populations.npz')

    def setting(f, r, a):
        beta, tau = goal[f'{r}/{a:g}/both/setting'] if f == 'goal family' else (random[f'{f}/{r}/{a:g}/beta'][0], random[f'{f}/{r}/{a:g}/tau'])
        return float(beta), int(tau)

    jobs = [(f, r, a, *setting(f, r, a), s) for f in FAMILIES for r in RULES for a in ALPHAS for s in range(3)]
    N, E = parallel(largest_norm, jobs, 2), parallel(errors, [(s, k) for s in POPULATIONS for k in ROUNDS])
    norms = [max(x for job, x in N.items() if job[0] == f) for f in FAMILIES]
    A = np.array([[E[(s, k)] for s in POPULATIONS] for k in ROUNDS]).mean(1)
    save('hessian_estimates', dict(draws=DRAWS, m=M, alpha=ALPHA, beta=BETA), A=A, rounds=ROUNDS, estimates=ESTIMATES, families=FAMILIES, largest_norm=norms)
    print('largest Hessian norm along training:', ', '.join(f'{f} {x:.2f}' for f, x in zip(FAMILIES, norms)))
    for k, a in zip(ROUNDS, A):
        print(f'after {k:3d} rounds: |Hv| {np.sqrt(a[0, 2]):.4f};', '; '.join(
            f'{e} bias {np.sqrt(max(b, 0) / h):.2f}, standard deviation {np.sqrt(v / h):.2f}' for e, (b, v, h) in zip(ESTIMATES, a)))
