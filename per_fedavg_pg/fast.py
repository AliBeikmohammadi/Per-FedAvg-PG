"""Python interface of the C kernel `fastsim.c`.

The kernel is compiled on first use with the C compiler of the system (clang, gcc or cc, or the
compiler of the package `ziglang`, which pip can install on every platform). It simulates
the environments of `gridworld.py` and `neural.py` and computes the estimates. It does not use
fused multiply-add, fast-math or the maths library of the system, so the results do not depend on
the compiler or on the optimization flags.
"""
import ctypes as C
import hashlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, 'fastsim.c')
ESTIMATES = {'plain': 0, 'causal': 1, 'lvc': 2}                 # estimates of the policy Hessian
RULES = {'exact': 0, 'fo': 1, 'fedavg': 2}                      # update rules


# ---------------------------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------------------------

def _compilers():
    for name in (os.environ.get('CC'), 'clang', 'gcc', 'cc'):
        if name and shutil.which(name.split()[0]):
            yield name.split()
    if importlib.util.find_spec('ziglang'):
        yield [sys.executable, '-m', 'ziglang', 'cc']


def _compile(target):
    """Try every compiler with and without instructions of this processor. Returns True on success."""
    flags = ['-O3', '-ffp-contract=off', '-shared'] + ([] if os.name == 'nt' else ['-fPIC'])
    part = f'{target}.{os.getpid()}'
    for compiler in _compilers():
        for native in (['-march=native'], []):
            done = subprocess.run([*compiler, *flags, *native, '-o', part, _SRC], capture_output=True)
            if done.returncode == 0 and os.path.exists(part):
                try:
                    os.replace(part, target)
                except OSError:                                 # another process was faster (Windows)
                    os.remove(part)
                return True
    return False


def _load():
    with open(_SRC, 'rb') as f:
        key = f.read() + f'{platform.node()} {platform.machine()} {platform.system()}'.encode()
    name = f'_fastsim_{hashlib.sha256(key).hexdigest()[:12]}.{"dll" if os.name == "nt" else "so"}'
    folders = [_HERE, os.path.join(tempfile.gettempdir(), 'per_fedavg_pg')]          # the second one if the first is read-only
    for folder in folders:
        target = os.path.join(folder, name)
        if os.path.exists(target):
            return C.CDLL(target)
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        if os.access(folder, os.W_OK) and _compile(os.path.join(folder, name)):
            return C.CDLL(os.path.join(folder, name))
    raise RuntimeError('No working C compiler was found. Install gcc or clang, or run "pip install ziglang".')


_lib = _load()
_double = C.c_double


def _d(a):
    return a.ctypes.data_as(C.POINTER(C.c_double))


def _i4(a):
    return a.ctypes.data_as(C.POINTER(C.c_int32))


def _i8(a):
    return a.ctypes.data_as(C.POINTER(C.c_int64))


# ---------------------------------------------------------------------------------------------
# Tabular tasks
# ---------------------------------------------------------------------------------------------

class TabularPopulation:
    """Agents with `gridworld.GridMDP`s that share the states, the actions, the horizon and gamma.
    A policy is an array of logits with one row per state."""

    def __init__(self, mdps):
        first = mdps[0]
        self.n, self.S, self.A, self.H, self.gamma = len(mdps), first.S, first.A, first.H, first.gamma
        self.disc = np.ascontiguousarray(first.disc, float)
        self.nxt = np.ascontiguousarray([m.nxt for m in mdps], np.int32)
        self.r = np.ascontiguousarray([m.r for m in mdps], float)
        self.mu = np.ascontiguousarray([m.mu for m in mdps], float)
        cdf = np.cumsum(self.mu, axis=1)
        self.cdf = np.ascontiguousarray(cdf / cdf[:, -1:])

    def _dims(self):
        return self.S, self.A, self.H, _d(self.disc)

    def _env(self, i):
        return _i4(self.nxt[i]), _d(self.r[i])

    def uniforms(self, m):
        """Number of uniform random numbers that a batch of m trajectories consumes."""
        return m * (self.H + 2)

    # ---- estimates from sampled trajectories (U: uniform random numbers) ----

    def gradient_estimate(self, i, theta, m, U):
        out = np.empty((self.S, self.A))
        _lib.tab_pg(*self._dims(), *self._env(i), _d(self.cdf[i]), _d(theta), m, _d(U), _d(out))
        return out

    def hessian_estimate(self, i, theta, v, m, U, estimate='plain'):
        """Estimate of the product of the policy Hessian with v."""
        out = np.empty((self.S, self.A))
        v = np.ascontiguousarray(v, float)
        _lib.tab_hvp(*self._dims(), *self._env(i), _d(self.cdf[i]), _d(theta), _d(v), m, _d(U), ESTIMATES[estimate], _d(out))
        return out

    # ---- exact values by dynamic programming ----

    def exact(self, i, theta):
        """Return J_i(theta) and its gradient."""
        J, g = C.c_double(), np.empty((self.S, self.A))
        theta = np.ascontiguousarray(theta, float)
        _lib.tab_exact(*self._dims(), *self._env(i), _d(self.mu[i]), _d(theta), C.byref(J), _d(g))
        return J.value, g

    def exact_hessian_product(self, i, theta, v, eps=1e-5):
        """Product of the policy Hessian with v, by central differences of the exact gradient."""
        length = np.sqrt((v * v).sum())
        if length < 1e-12:
            return np.zeros_like(v)
        u = v / length
        return length * (self.exact(i, theta + eps * u)[1] - self.exact(i, theta - eps * u)[1]) / (2 * eps)

    def optimum(self, i):
        """Optimal return of agent i (backward induction)."""
        V = np.zeros(self.S)
        for h in range(self.H, -1, -1):
            V = self.disc[h] * self.r[i] + V[self.nxt[i]].max(axis=1)
        return float((self.mu[i] * V).sum())

    # ---- one communication round, in place ----

    def round(self, theta, rng, rule, alpha, beta, tau, m_in, m_h, m_out, estimate='plain', eta=1.0):
        """Round with sampled trajectories. eta is the server step size (1: plain averaging)."""
        start = theta.copy() if eta != 1.0 else None
        order = np.ascontiguousarray(rng.choice(self.n, size=self.n, replace=False), np.int64)
        U = rng.random(self.n * tau * self.uniforms(m_in + m_out + (0 if rule == 'fo' else m_h)))
        _lib.tab_round(*self._dims(), self.n, _i8(order), _i4(self.nxt), _d(self.r), _d(self.cdf), _d(theta), RULES[rule],
                       _double(alpha), _double(beta), tau, m_in, m_h, m_out, ESTIMATES[estimate], _d(U))
        if start is not None:
            theta[:] = start + eta * (theta - start)

    def round_exact(self, theta, rule, alpha, beta, tau):
        """Round without noise: every estimate is replaced by its exact value."""
        _lib.tab_round_exact(*self._dims(), self.n, _i4(self.nxt), _d(self.r), _d(self.mu), _d(theta), RULES[rule],
                             _double(alpha), _double(beta), tau)

    def round_mixing(self, w, v, lam, rng, beta, beta_lam, tau, m_w, m_v):
        """Round of the adaptive mixture lam_i v_i + (1 - lam_i) w of a private and a global policy."""
        order = np.ascontiguousarray(rng.choice(self.n, size=self.n, replace=False), np.int64)
        U = rng.random(self.n * tau * self.uniforms(m_w + m_v))
        _lib.tab_round_mix(*self._dims(), self.n, _i8(order), _i4(self.nxt), _d(self.r), _d(self.cdf), _d(w), _d(v), _d(lam),
                           _double(beta), _double(beta_lam), tau, m_w, m_v, _d(U))


# ---------------------------------------------------------------------------------------------
# Continuous navigation
# ---------------------------------------------------------------------------------------------

from . import neural as _N                                                               # noqa: E402

_DIRS = np.ascontiguousarray(_N.DIRS, float)
_DISC = np.ascontiguousarray(_N.DISC, float)


def navigation_agent(goal, heading=0.0):
    """Agent with the given goal position and heading offset (rotation of its eight directions).
    The kernel also supports a constant drift and other initial distributions, which are not used here."""
    drift, start = (0.0, 0.0), (-1.0, 1.0, -1.0, 1.0)
    return np.array([*goal, np.cos(heading), np.sin(heading), *drift, *start], float)


class NavigationPolicy:
    """Policy class for the continuous navigation task.

    kind 'mlp'    : network with 32 tanh units and a softmax output (d = 360)
    kind 'linear' : log-linear policy with an 8 x 8 grid of normalized Gaussian features (d = 512)
    """

    def __init__(self, kind):
        self.kind = kind
        self._prefix = {'mlp': 'nn', 'linear': 'll'}[kind]
        self.d = {'mlp': _N.D, 'linear': 512}[kind]

    def _call(self, name, env, *args):
        return getattr(_lib, f'{self._prefix}_{name}')(_d(env), _N.H, _d(_DISC), _double(_N.STEP), _double(_N.GOAL_R), _d(_DIRS), *args)

    def init(self):
        return _N.init_theta() if self.kind == 'mlp' else np.zeros(self.d)

    def gradient_estimate(self, env, theta, m, rng):
        out = np.empty(self.d)
        self._call('pg', env, _d(theta), m, _d(rng.random(m * (_N.H + 3))), _d(out))
        return out

    def hessian_estimate(self, env, theta, v, m, rng, estimate='plain'):
        out = np.empty(self.d)
        self._call('hvp', env, _d(theta), _d(v), m, _d(rng.random(m * (_N.H + 3))), ESTIMATES[estimate], _d(out))
        return out

    def value(self, env, theta, m, rng):
        """Monte Carlo estimates of the return and of the success rate (share of episodes that visit the goal region)."""
        ret, success = C.c_double(), C.c_double()
        self._call('value', env, _d(theta), m, _d(rng.random(m * (_N.H + 3))), C.byref(ret), C.byref(success))
        return ret.value, success.value

    def direction(self, env, theta, rule, alpha, m_in, m_h, m_out, rng, estimate='plain'):
        """Estimated ascent direction of one local step."""
        if rule == 'fedavg':
            return self.gradient_estimate(env, theta, m_in + m_h + m_out, rng)
        adapted = theta + alpha * self.gradient_estimate(env, theta, m_in, rng)
        g_out = self.gradient_estimate(env, adapted, m_out, rng)
        if rule == 'fo':
            return g_out
        return g_out + alpha * self.hessian_estimate(env, theta, g_out, m_h, rng, estimate)

    def train(self, envs, rule, rounds, tau, alpha, beta, m_in, m_h, m_out, seed, estimate='plain'):
        """Per-FedAvg-PG or FedAvg-PG with full participation. Returns the parameter after the last round."""
        rng, theta = np.random.default_rng(seed), self.init()
        for _ in range(rounds):
            total = np.zeros_like(theta)
            for i in rng.choice(len(envs), size=len(envs), replace=False):
                local = theta.copy()
                for _ in range(tau):
                    local += beta * self.direction(envs[i], local, rule, alpha, m_in, m_h, m_out, rng, estimate)
                total += local
            theta = total / len(envs)
        return theta
