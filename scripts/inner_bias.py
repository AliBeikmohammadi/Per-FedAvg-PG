"""Bias of the meta-gradient estimate that is caused by sampling the adaptation step (tabular).

For random populations that differ in all three components, the script computes the bias of the estimate as a function
of the inner batch m_in, at the uniform policy and at a trained one. The outer expectation is exact (dynamic
programming). The expectation over the inner batch is a mean over many batches, in which the linear term of the Taylor
expansion, whose expectation is zero, is subtracted to reduce the variance. Squared norms are products of the means over
two independent halves of the draws and therefore free of Monte Carlo bias. The script reports the root mean square over
agents and populations relative to that of the meta-gradients.
"""
from common import np, parallel, protocol, save
from per_fedavg_pg.populations import random_population

ALPHAS, BATCHES, DRAWS, POPULATIONS = [2.0, 20.0], [1, 2, 5, 10, 20, 50, 100, 200, 500], 2000, range(10)
TRAINING = [0, 20]                                                    # rounds of the exact variant with beta = 1


def run(job):
    """Mean over the agents of: squared bias (exact variant), squared bias (first-order variant), |grad F_i|^2."""
    seed, rounds, alpha, m = job
    population, rng = random_population('all', seed)[0], np.random.default_rng([seed, rounds, m])
    theta = protocol.train(population, 'exact', alpha, 1.0, seed, [rounds])[rounds] if rounds else np.zeros((25, 4))
    out = np.zeros(3)
    for i in range(population.n):
        g = population.exact(i, theta)[1]
        adapted = theta + alpha * g
        g_plus = population.exact(i, adapted)[1]
        eps, H = 1e-5, np.zeros((100, 100))                                     # Hessian of J_i at the adapted parameter
        for j in range(100):
            e = np.zeros(100)
            e[j] = eps
            H[:, j] = (population.exact(i, adapted + e.reshape(25, 4))[1] - population.exact(i, adapted - e.reshape(25, 4))[1]).ravel() / (2 * eps)
        product = lambda x: x + alpha * population.exact_hessian_product(i, theta, x)       # (I + alpha H_i) x
        half = np.zeros((2, 25, 4))                                             # means over two independent halves of the draws
        for d in range(DRAWS):
            step = alpha * (population.gradient_estimate(i, theta, m, rng.random(population.uniforms(m))) - g)
            half[d % 2] += (population.exact(i, adapted + step)[1] - g_plus - (H * step.ravel()).sum(1).reshape(25, 4)) / (DRAWS // 2)
        exact, omitted = [product(x) for x in half], alpha * population.exact_hessian_product(i, theta, g_plus)
        out += np.array([(exact[0] * exact[1]).sum(), ((half[0] - omitted) * (half[1] - omitted)).sum(), (product(g_plus) ** 2).sum()]) / population.n
    return out


if __name__ == '__main__':
    R = parallel(run, [(s, k, a, m) for s in POPULATIONS for k in TRAINING for a in ALPHAS for m in BATCHES])
    X = np.array([[[[R[(s, k, a, m)] for s in POPULATIONS] for m in BATCHES] for a in ALPHAS] for k in TRAINING])
    save('inner_bias', dict(draws=DRAWS, beta=1.0), X=X, training=TRAINING, alpha=ALPHAS, m=BATCHES)
    mean = X.mean(3)
    for i, k in enumerate(TRAINING):
        for j, a in enumerate(ALPHAS):
            e, f, s = mean[i, j].T
            print(f'{k:3d} rounds, alpha = {a:g}: exact', ' '.join(f'{x:.1e}' for x in np.sqrt(np.maximum(e, 0) / s)), '| first-order', ' '.join(f'{x:.2f}' for x in np.sqrt(f / s)), f'| m_in = {BATCHES}')
