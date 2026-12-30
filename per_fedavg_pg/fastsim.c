/* Simulation kernel for the tabular and the continuous experiments.
 *
 * It simulates the environments of gridworld.py and neural.py and computes the estimates
 * from a stream of uniform random numbers that the caller provides. exp and tanh are implemented
 * here, and the file is compiled without fused multiply-add or fast-math, so results do
 * not depend on the compiler or on the maths library.
 *
 * Estimates of the policy Hessian (argument est), as products (1/m) sum_j U(xi_j) v with
 *   0 plain  : sum_t r_t Psi_t (Psi_H . v),  Psi_t = sum_{h<=t} psi_h   unbiased, score function
 *   1 causal : sum_t r_t Psi_t (Psi_t . v)                              unbiased, DiCE
 *   2 lvc    : sum_h R^h psi_h (psi_h . v)                              biased, low variance (ProMP)
 * plus, in all three, the term sum_h R^h (grad psi_h) v. Here psi_h = grad log pi(a_h|s_h),
 * R^h = sum_{t>=h} r_t, and the rewards r_t include the discount.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

/* ---------------------------------------------------------------- maths --- */
static inline double xexp(double x) {
    x = x < -700.0 ? -700.0 : x;
    x = x > 700.0 ? 700.0 : x;
    double t = x * 1.4426950408889634 + 6755399441055744.0;      /* round to integer */
    int64_t n;
    memcpy(&n, &t, 8);
    double fn = t - 6755399441055744.0;
    double r = x - fn * 6.93145751953125e-1;
    r -= fn * 1.42860682030941723212e-6;
    double p = 1.0 / 6227020800.0;
    p = p * r + 1.0 / 479001600.0;
    p = p * r + 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    int64_t e = (int64_t)((uint64_t)(n + 1023) << 52);
    double s;
    memcpy(&s, &e, 8);
    return p * s;
}

/* ================================================================ tabular == */
typedef struct {
    int S, A, H;                 /* horizon H: time steps 0..H */
    const double *disc;          /* gamma^t, t = 0..H */
} tabdim;

static void softmax_table(int S, int A, const double *th, double *pi) {
    for (int s = 0; s < S; s++) {
        const double *z = th + s * A;
        double mx = z[0], sum = 0.0;
        for (int a = 1; a < A; a++) mx = z[a] > mx ? z[a] : mx;
        for (int a = 0; a < A; a++) { pi[s * A + a] = xexp(z[a] - mx); sum += pi[s * A + a]; }
        for (int a = 0; a < A; a++) pi[s * A + a] /= sum;
    }
}

/* one batch: U holds m initial-state uniforms, then m*(H+1) action uniforms */
static void tab_batch(const tabdim *D, const int32_t *nxt, const double *r, const double *mucdf,
                      const double *pi, int m, const double *U, int32_t *ss, int32_t *aa, double *RR) {
    int T = D->H + 1, A = D->A, S = D->S;
    for (int j = 0; j < m; j++) {
        double u0 = U[j];
        int lo = 0, hi = S;                       /* searchsorted(side='right') */
        while (lo < hi) { int mid = (lo + hi) >> 1; if (u0 < mucdf[mid]) hi = mid; else lo = mid + 1; }
        int s = lo < S ? lo : S - 1;
        const double *u = U + m + (size_t)j * T;
        int32_t *sj = ss + (size_t)j * T, *aj = aa + (size_t)j * T;
        double *Rj = RR + (size_t)j * T;
        for (int h = 0; h < T; h++) {
            const double *p = pi + s * A;
            double c = 0.0; int a = 0;
            for (int b = 0; b < A; b++) { c += p[b]; a += u[h] > c; }
            if (a > A - 1) a = A - 1;
            sj[h] = s; aj[h] = a; Rj[h] = r[s] * D->disc[h];
            s = nxt[s * A + a];
        }
        for (int h = T - 2; h >= 0; h--) Rj[h] += Rj[h + 1];
    }
}

static void tab_pg_(const tabdim *D, const int32_t *nxt, const double *r, const double *mucdf,
                    const double *th, int m, const double *U, double *g, double *pi,
                    int32_t *ss, int32_t *aa, double *RR) {
    int T = D->H + 1, A = D->A, S = D->S;
    softmax_table(S, A, th, pi);
    tab_batch(D, nxt, r, mucdf, pi, m, U, ss, aa, RR);
    memset(g, 0, sizeof(double) * S * A);
    for (size_t q = 0; q < (size_t)m * T; q++) {
        double w = RR[q];
        if (w == 0.0) continue;
        double *gs = g + ss[q] * A; const double *p = pi + ss[q] * A;
        for (int b = 0; b < A; b++) gs[b] -= w * p[b];
        gs[aa[q]] += w;
    }
    for (int i = 0; i < S * A; i++) g[i] /= m;
}

static void tab_hvp_(const tabdim *D, const int32_t *nxt, const double *r, const double *mucdf,
                     const double *th, const double *v, int m, const double *U, int est, double *out,
                     double *pi, int32_t *ss, int32_t *aa, double *RR, double *cs, double *pvs, double *cc) {
    int T = D->H + 1, A = D->A, S = D->S;
    softmax_table(S, A, th, pi);
    tab_batch(D, nxt, r, mucdf, pi, m, U, ss, aa, RR);
    memset(out, 0, sizeof(double) * S * A);
    memset(cs, 0, sizeof(double) * S);
    for (int s = 0; s < S; s++) {
        double q = 0.0;
        for (int b = 0; b < A; b++) q += pi[s * A + b] * v[s * A + b];
        pvs[s] = q;
    }
    for (int j = 0; j < m; j++) {
        const int32_t *sj = ss + (size_t)j * T, *aj = aa + (size_t)j * T;
        const double *Rj = RR + (size_t)j * T;
        if (Rj[0] == 0.0) continue;
        double C = 0.0;
        for (int h = 0; h < T; h++) { cc[h] = v[sj[h] * A + aj[h]] - pvs[sj[h]]; C += cc[h]; }
        if (est == 1) {                                   /* W_h = sum_{t>=h} r_t C_t */
            double run = 0.0;
            for (int h = 0; h < T; h++) { run += cc[h]; cc[h] = run; }
            double acc = 0.0;
            for (int h = T - 1; h >= 0; h--) {
                double rt = Rj[h] - (h + 1 < T ? Rj[h + 1] : 0.0);
                acc += rt * cc[h]; cc[h] = acc;
            }
        }
        for (int h = 0; h < T; h++) {
            double w = est == 0 ? Rj[h] * C : est == 1 ? cc[h] : Rj[h] * cc[h];
            double *os = out + sj[h] * A; const double *p = pi + sj[h] * A;
            for (int b = 0; b < A; b++) os[b] -= w * p[b];
            os[aj[h]] += w;
            cs[sj[h]] += Rj[h];
        }
    }
    for (int s = 0; s < S; s++)
        for (int b = 0; b < A; b++) {
            double p = pi[s * A + b];
            out[s * A + b] = out[s * A + b] / m - (cs[s] / m) * (p * v[s * A + b] - p * pvs[s]);
        }
}

typedef struct { double *pi, *RR, *cs, *pvs, *cc, *g1, *g2, *g3, *t1; int32_t *ss, *aa; } tabws;
static tabws tabws_new(int S, int A, int T, int m) {
    tabws w;
    w.pi = malloc(sizeof(double) * S * A); w.RR = malloc(sizeof(double) * (size_t)m * T);
    w.cs = malloc(sizeof(double) * S); w.pvs = malloc(sizeof(double) * S); w.cc = malloc(sizeof(double) * T);
    w.g1 = malloc(sizeof(double) * S * A); w.g2 = malloc(sizeof(double) * S * A);
    w.g3 = malloc(sizeof(double) * S * A); w.t1 = malloc(sizeof(double) * S * A);
    w.ss = malloc(sizeof(int32_t) * (size_t)m * T); w.aa = malloc(sizeof(int32_t) * (size_t)m * T);
    return w;
}
static void tabws_free(tabws *w) {
    free(w->pi); free(w->RR); free(w->cs); free(w->pvs); free(w->cc); free(w->g1); free(w->g2);
    free(w->g3); free(w->t1); free(w->ss); free(w->aa);
}

API void tab_pg(int S, int A, int H, const double *disc, const int32_t *nxt, const double *r,
            const double *mucdf, const double *th, int m, const double *U, double *g) {
    tabdim D = {S, A, H, disc}; tabws w = tabws_new(S, A, H + 1, m);
    tab_pg_(&D, nxt, r, mucdf, th, m, U, g, w.pi, w.ss, w.aa, w.RR);
    tabws_free(&w);
}
API void tab_hvp(int S, int A, int H, const double *disc, const int32_t *nxt, const double *r,
             const double *mucdf, const double *th, const double *v, int m, const double *U, int est, double *out) {
    tabdim D = {S, A, H, disc}; tabws w = tabws_new(S, A, H + 1, m);
    tab_hvp_(&D, nxt, r, mucdf, th, v, m, U, est, out, w.pi, w.ss, w.aa, w.RR, w.cs, w.pvs, w.cc);
    tabws_free(&w);
}

/* One communication round. variant: 0 exact, 1 first-order, 2 FedAvg-PG.
 * order: agents in the order in which they consume the uniforms. */
API void tab_round(int S, int A, int H, const double *disc, int n, const int64_t *order, const int32_t *nxt,
               const double *r, const double *mucdf, double *theta, int variant, double alpha, double beta,
               int tau, int m_in, int m_h, int m_out, int est, const double *U) {
    tabdim D = {S, A, H, disc};
    int d = S * A, T = H + 1, M = m_in + m_h + m_out;
    tabws w = tabws_new(S, A, T, M);
    double *acc = calloc(d, sizeof(double)), *th = malloc(sizeof(double) * d);
    for (int q = 0; q < n; q++) {
        int i = (int)order[q];
        const int32_t *nx = nxt + (size_t)i * d; const double *ri = r + (size_t)i * S, *mu = mucdf + (size_t)i * S;
        memcpy(th, theta, sizeof(double) * d);
        for (int t = 0; t < tau; t++) {
            if (variant == 2) {
                tab_pg_(&D, nx, ri, mu, th, M, U, w.g2, w.pi, w.ss, w.aa, w.RR); U += (size_t)M * (T + 1);
            } else {
                tab_pg_(&D, nx, ri, mu, th, m_in, U, w.g1, w.pi, w.ss, w.aa, w.RR); U += (size_t)m_in * (T + 1);
                for (int c = 0; c < d; c++) w.t1[c] = th[c] + alpha * w.g1[c];
                tab_pg_(&D, nx, ri, mu, w.t1, m_out, U, w.g2, w.pi, w.ss, w.aa, w.RR); U += (size_t)m_out * (T + 1);
                if (variant == 0) {
                    tab_hvp_(&D, nx, ri, mu, th, w.g2, m_h, U, est, w.g3, w.pi, w.ss, w.aa, w.RR, w.cs, w.pvs, w.cc);
                    U += (size_t)m_h * (T + 1);
                    for (int c = 0; c < d; c++) w.g2[c] = w.g2[c] + alpha * w.g3[c];
                }
            }
            for (int c = 0; c < d; c++) th[c] += beta * w.g2[c];
        }
        for (int c = 0; c < d; c++) acc[c] += th[c];
    }
    for (int c = 0; c < d; c++) theta[c] = acc[c] / n;
    free(acc); free(th); tabws_free(&w);
}

/* One round of adaptive global-local mixing: agent i deploys lam_i v_i + (1-lam_i) w_i.
 * w is averaged by the server, v_i and lam_i stay on the agent. */
API void tab_round_mix(int S, int A, int H, const double *disc, int n, const int64_t *order, const int32_t *nxt,
                   const double *r, const double *mucdf, double *wglob, double *v, double *lam,
                   double beta, double beta_lam, int tau, int m_w, int m_v, const double *U) {
    tabdim D = {S, A, H, disc};
    int d = S * A, T = H + 1, M = m_w > m_v ? m_w : m_v;
    tabws ws = tabws_new(S, A, T, M);
    double *acc = calloc(d, sizeof(double)), *w = malloc(sizeof(double) * d);
    for (int q = 0; q < n; q++) {
        int i = (int)order[q];
        const int32_t *nx = nxt + (size_t)i * d; const double *ri = r + (size_t)i * S, *mu = mucdf + (size_t)i * S;
        double *vi = v + (size_t)i * d;
        memcpy(w, wglob, sizeof(double) * d);
        for (int t = 0; t < tau; t++) {
            double L = lam[i], dot = 0.0;
            for (int c = 0; c < d; c++) ws.t1[c] = L * vi[c] + (1.0 - L) * w[c];
            tab_pg_(&D, nx, ri, mu, w, m_w, U, ws.g1, ws.pi, ws.ss, ws.aa, ws.RR); U += (size_t)m_w * (T + 1);
            tab_pg_(&D, nx, ri, mu, ws.t1, m_v, U, ws.g2, ws.pi, ws.ss, ws.aa, ws.RR); U += (size_t)m_v * (T + 1);
            for (int c = 0; c < d; c++) dot += ws.g2[c] * (vi[c] - w[c]);
            for (int c = 0; c < d; c++) { w[c] += beta * ws.g1[c]; vi[c] += beta * L * ws.g2[c]; }
            L += beta_lam * dot;
            lam[i] = L < 0.0 ? 0.0 : L > 1.0 ? 1.0 : L;
        }
        for (int c = 0; c < d; c++) acc[c] += w[c];
    }
    for (int c = 0; c < d; c++) wglob[c] = acc[c] / n;
    free(acc); free(w); tabws_free(&ws);
}

/* exact J and grad J by finite-horizon dynamic programming */
API void tab_exact(int S, int A, int H, const double *disc, const int32_t *nxt, const double *r,
               const double *mu, const double *th, double *J, double *g) {
    int T = H + 1;
    double *pi = malloc(sizeof(double) * S * A), *p = calloc((size_t)T * S, sizeof(double));
    double *V = calloc((size_t)(T + 1) * S, sizeof(double));
    softmax_table(S, A, th, pi);
    memcpy(p, mu, sizeof(double) * S);
    for (int h = 0; h < H; h++)
        for (int s = 0; s < S; s++)
            for (int a = 0; a < A; a++) p[(size_t)(h + 1) * S + nxt[s * A + a]] += p[(size_t)h * S + s] * pi[s * A + a];
    memset(g, 0, sizeof(double) * S * A);
    for (int h = H; h >= 0; h--)
        for (int s = 0; s < S; s++) {
            double x = 0.0, rr = disc[h] * r[s];
            for (int a = 0; a < A; a++) x += pi[s * A + a] * (rr + V[(size_t)(h + 1) * S + nxt[s * A + a]]);
            V[(size_t)h * S + s] = x;
            for (int a = 0; a < A; a++)
                g[s * A + a] += p[(size_t)h * S + s] * pi[s * A + a] * (rr + V[(size_t)(h + 1) * S + nxt[s * A + a]] - x);
        }
    double q = 0.0;
    for (int s = 0; s < S; s++) q += mu[s] * V[s];
    *J = q;
    free(pi); free(p); free(V);
}

/* One noise-free round: every estimate is replaced by its exact value (dynamic programming;
 * the Hessian-vector product by central differences of the exact gradient). */
API void tab_round_exact(int S, int A, int H, const double *disc, int n, const int32_t *nxt, const double *r,
                     const double *mu, double *theta, int variant, double alpha, double beta, int tau) {
    int d = S * A;
    double *acc = calloc(d, sizeof(double)), *th = malloc(sizeof(double) * d), *t1 = malloc(sizeof(double) * d);
    double *g1 = malloc(sizeof(double) * d), *g2 = malloc(sizeof(double) * d), *gp = malloc(sizeof(double) * d);
    double *gm = malloc(sizeof(double) * d), J;
    for (int i = 0; i < n; i++) {
        const int32_t *nx = nxt + (size_t)i * d; const double *ri = r + (size_t)i * S, *mi = mu + (size_t)i * S;
        memcpy(th, theta, sizeof(double) * d);
        for (int t = 0; t < tau; t++) {
            tab_exact(S, A, H, disc, nx, ri, mi, th, &J, g2);
            if (variant != 2) {
                memcpy(g1, g2, sizeof(double) * d);
                for (int c = 0; c < d; c++) t1[c] = th[c] + alpha * g1[c];
                tab_exact(S, A, H, disc, nx, ri, mi, t1, &J, g2);
                if (variant == 0) {
                    double nv = 0.0;
                    for (int c = 0; c < d; c++) nv += g2[c] * g2[c];
                    if (nv > 1e-24) {
                        double e = 1e-5 / __builtin_sqrt(nv);
                        for (int c = 0; c < d; c++) t1[c] = th[c] + e * g2[c];
                        tab_exact(S, A, H, disc, nx, ri, mi, t1, &J, gp);
                        for (int c = 0; c < d; c++) t1[c] = th[c] - e * g2[c];
                        tab_exact(S, A, H, disc, nx, ri, mi, t1, &J, gm);
                        for (int c = 0; c < d; c++) g2[c] += alpha * (gp[c] - gm[c]) / (2.0 * e);
                    }
                }
            }
            for (int c = 0; c < d; c++) th[c] += beta * g2[c];
        }
        for (int c = 0; c < d; c++) acc[c] += th[c];
    }
    for (int c = 0; c < d; c++) theta[c] = acc[c] / n;
    free(acc); free(th); free(t1); free(g1); free(g2); free(gp); free(gm);
}

/* ================================================================= neural == */
#define NH 32
#define NA 8
#define ND (2 * NH + NH + NH * NA + NA)
/* parameter layout: W1 (2 x NH), b1 (NH), W2 (NH x NA), b2 (NA) */
#define OB1 (2 * NH)
#define OW2 (3 * NH)
#define OB2 (3 * NH + NH * NA)

static inline void fwd(const double *restrict th, double x0, double x1, double *restrict h, double *restrict pi) {
    double e[NH], l[NA];
    for (int i = 0; i < NH; i++) {
        double z = x0 * th[i] + x1 * th[NH + i] + th[OB1 + i];
        double az = z < 0 ? -z : z;
        e[i] = xexp(2.0 * (az > 40.0 ? 40.0 : az));
        double y = 1.0 - 2.0 / (e[i] + 1.0);
        h[i] = z < 0 ? -y : y;
    }
    for (int a = 0; a < NA; a++) l[a] = th[OB2 + a];
    for (int i = 0; i < NH; i++)
        for (int a = 0; a < NA; a++) l[a] += h[i] * th[OW2 + i * NA + a];
    double mx = l[0], sum = 0.0;
    for (int a = 1; a < NA; a++) mx = l[a] > mx ? l[a] : mx;
    for (int a = 0; a < NA; a++) pi[a] = xexp(l[a] - mx);
    for (int a = 0; a < NA; a++) sum += pi[a];
    for (int a = 0; a < NA; a++) pi[a] /= sum;
}

/* env: goal x, goal y, cos(phi), sin(phi), wind x, wind y, init box (xlo, xhi, ylo, yhi) */
typedef struct { double *x, *h, *pi, *R; int32_t *a; } nbatch;

static void nn_rollout(const double *env, int H, const double *disc, double step, double goal_r, const double *dirs,
                       const double *th, int m, const double *U, nbatch *B) {
    int T = H + 1;
    double dx[NA], dy[NA];
    for (int a = 0; a < NA; a++) {
        dx[a] = step * (env[2] * dirs[2 * a] - env[3] * dirs[2 * a + 1]) + env[4];
        dy[a] = step * (env[3] * dirs[2 * a] + env[2] * dirs[2 * a + 1]) + env[5];
    }
    for (int j = 0; j < m; j++) {
        double p0 = env[6] + (env[7] - env[6]) * U[2 * j], p1 = env[8] + (env[9] - env[8]) * U[2 * j + 1];
        const double *u = U + 2 * m + (size_t)j * T;
        double *Rj = B->R + (size_t)j * T;
        for (int t = 0; t < T; t++) {
            size_t q = (size_t)j * T + t;
            B->x[2 * q] = p0; B->x[2 * q + 1] = p1;
            fwd(th, p0, p1, B->h + q * NH, B->pi + q * NA);
            double c = 0.0; int a = 0;
            for (int b = 0; b < NA; b++) { c += B->pi[q * NA + b]; a += u[t] > c; }
            if (a > NA - 1) a = NA - 1;
            B->a[q] = a;
            double gx = p0 - env[0], gy = p1 - env[1];
            Rj[t] = (gx * gx + gy * gy <= goal_r * goal_r) ? disc[t] : 0.0;
            p0 += dx[a]; p1 += dy[a];
            p0 = p0 < -1.0 ? -1.0 : p0 > 1.0 ? 1.0 : p0;
            p1 = p1 < -1.0 ? -1.0 : p1 > 1.0 ? 1.0 : p1;
        }
        for (int t = T - 2; t >= 0; t--) Rj[t] += Rj[t + 1];
    }
}

static nbatch nb_new(size_t N) {
    nbatch B;
    B.x = malloc(sizeof(double) * 2 * N); B.h = malloc(sizeof(double) * NH * N);
    B.pi = malloc(sizeof(double) * NA * N); B.R = malloc(sizeof(double) * N); B.a = malloc(sizeof(int32_t) * N);
    return B;
}
static void nb_free(nbatch *B) { free(B->x); free(B->h); free(B->pi); free(B->R); free(B->a); }

static void transpose_w2(const double *th, double *W2t) {
    for (int a = 0; a < NA; a++) for (int i = 0; i < NH; i++) W2t[a * NH + i] = th[OW2 + i * NA + a];
}

/* accumulate the gradient of w log pi(a|x) */
static inline void backprop(const double *restrict W2t, const double *restrict x, const double *restrict h,
                            const double *restrict dl, double *restrict g) {
    double dh[NH] = {0}, dz[NH];
    for (int a = 0; a < NA; a++) for (int i = 0; i < NH; i++) dh[i] += dl[a] * W2t[a * NH + i];
    for (int i = 0; i < NH; i++) dz[i] = dh[i] * (1.0 - h[i] * h[i]);
    for (int i = 0; i < NH; i++) g[i] += x[0] * dz[i];
    for (int i = 0; i < NH; i++) g[NH + i] += x[1] * dz[i];
    for (int i = 0; i < NH; i++) g[OB1 + i] += dz[i];
    for (int i = 0; i < NH; i++) for (int a = 0; a < NA; a++) g[OW2 + i * NA + a] += h[i] * dl[a];
    for (int a = 0; a < NA; a++) g[OB2 + a] += dl[a];
}

API void nn_pg(const double *env, int H, const double *disc, double step, double goal_r, const double *dirs,
           const double *th, int m, const double *U, double *g) {
    size_t N = (size_t)m * (H + 1);
    nbatch B = nb_new(N);
    double W2t[NA * NH], dl[NA];
    transpose_w2(th, W2t);
    nn_rollout(env, H, disc, step, goal_r, dirs, th, m, U, &B);
    memset(g, 0, sizeof(double) * ND);
    for (size_t q = 0; q < N; q++) {
        double w = B.R[q];
        if (w == 0.0) continue;
        for (int a = 0; a < NA; a++) dl[a] = -B.pi[q * NA + a] * w;
        dl[B.a[q]] += w;
        backprop(W2t, B.x + 2 * q, B.h + q * NH, dl, g);
    }
    for (int c = 0; c < ND; c++) g[c] /= m;
    nb_free(&B);
}

API void nn_hvp(const double *env, int H, const double *disc, double step, double goal_r, const double *dirs,
            const double *th, const double *v, int m, const double *U, int est, double *out) {
    int T = H + 1;
    size_t N = (size_t)m * T;
    nbatch B = nb_new(N);
    double W2t[NA * NH], V2t[NA * NH], *cc = malloc(sizeof(double) * T);
    double *hd = malloc(sizeof(double) * (size_t)T * NH), *ld = malloc(sizeof(double) * (size_t)T * NA);
    transpose_w2(th, W2t); transpose_w2(v, V2t);
    nn_rollout(env, H, disc, step, goal_r, dirs, th, m, U, &B);
    memset(out, 0, sizeof(double) * ND);
    for (int j = 0; j < m; j++) {
        size_t q0 = (size_t)j * T;
        const double *Rj = B.R + q0;
        if (Rj[0] == 0.0) continue;
        double C = 0.0;
        for (int t = 0; t < T; t++) {                       /* directional derivatives */
            const double *x = B.x + 2 * (q0 + t), *h = B.h + (q0 + t) * NH, *pi = B.pi + (q0 + t) * NA;
            double *hdt = hd + (size_t)t * NH, *ldt = ld + (size_t)t * NA, mean = 0.0;
            for (int i = 0; i < NH; i++)
                hdt[i] = (1.0 - h[i] * h[i]) * (x[0] * v[i] + x[1] * v[NH + i] + v[OB1 + i]);
            for (int a = 0; a < NA; a++) ldt[a] = v[OB2 + a];
            for (int i = 0; i < NH; i++)
                for (int a = 0; a < NA; a++) ldt[a] += hdt[i] * th[OW2 + i * NA + a] + h[i] * v[OW2 + i * NA + a];
            for (int a = 0; a < NA; a++) mean += pi[a] * ldt[a];
            for (int a = 0; a < NA; a++) ldt[a] -= mean;
            cc[t] = ldt[B.a[q0 + t]];
            C += cc[t];
        }
        if (est == 1) {
            double run = 0.0, acc = 0.0;
            for (int t = 0; t < T; t++) { run += cc[t]; cc[t] = run; }
            for (int t = T - 1; t >= 0; t--) { acc += (Rj[t] - (t + 1 < T ? Rj[t + 1] : 0.0)) * cc[t]; cc[t] = acc; }
        }
        for (int t = 0; t < T; t++) {
            double R = Rj[t], w1 = est == 0 ? R * C : est == 1 ? cc[t] : R * cc[t];
            if (R == 0.0 && w1 == 0.0) continue;
            const double *x = B.x + 2 * (q0 + t), *h = B.h + (q0 + t) * NH, *pi = B.pi + (q0 + t) * NA;
            const double *hdt = hd + (size_t)t * NH, *ldt = ld + (size_t)t * NA;
            double dl[NA], dlR[NA], dh[NH] = {0}, dhR[NH] = {0}, dz[NH];
            for (int a = 0; a < NA; a++) dlR[a] = -pi[a] * R;
            dlR[B.a[q0 + t]] += R;
            for (int a = 0; a < NA; a++) dl[a] = -pi[a] * w1 - R * pi[a] * ldt[a];
            dl[B.a[q0 + t]] += w1;
            for (int a = 0; a < NA; a++)
                for (int i = 0; i < NH; i++) {
                    dh[i] += dl[a] * W2t[a * NH + i] + dlR[a] * V2t[a * NH + i];
                    dhR[i] += dlR[a] * W2t[a * NH + i];
                }
            for (int i = 0; i < NH; i++) dz[i] = dh[i] * (1.0 - h[i] * h[i]) - 2.0 * h[i] * hdt[i] * dhR[i];
            for (int i = 0; i < NH; i++) out[i] += x[0] * dz[i];
            for (int i = 0; i < NH; i++) out[NH + i] += x[1] * dz[i];
            for (int i = 0; i < NH; i++) out[OB1 + i] += dz[i];
            for (int i = 0; i < NH; i++)
                for (int a = 0; a < NA; a++) out[OW2 + i * NA + a] += h[i] * dl[a] + hdt[i] * dlR[a];
            for (int a = 0; a < NA; a++) out[OB2 + a] += dl[a];
        }
    }
    for (int c = 0; c < ND; c++) out[c] /= m;
    free(cc); free(hd); free(ld); nb_free(&B);
}

/* mean discounted return and fraction of episodes that visit the goal region */
API void nn_value(const double *env, int H, const double *disc, double step, double goal_r, const double *dirs,
              const double *th, int m, const double *U, double *ret, double *succ) {
    int T = H + 1;
    nbatch B = nb_new((size_t)m * T);
    nn_rollout(env, H, disc, step, goal_r, dirs, th, m, U, &B);
    double r = 0.0, s = 0.0;
    for (int j = 0; j < m; j++) { r += B.R[(size_t)j * T]; s += B.R[(size_t)j * T] > 0.0; }
    *ret = r / m; *succ = s / m;
    nb_free(&B);
}

/* ============================================================= log-linear == */
/* pi(a|x) prop. to exp(sum_j phi_j(x) theta[j,a]); phi is a normalized grid of P x P Gaussian
 * bumps, so |phi| <= 1. */
#define LP 8
#define LF (LP * LP)
#define LD (LF * NA)
#define LSIG 0.2

static inline void ll_feat(double x0, double x1, double *restrict phi) {
    double ex[LP], ey[LP], sx = 0.0, sy = 0.0;
    for (int i = 0; i < LP; i++) {
        double c = -1.0 + 2.0 * i / (LP - 1), dx = x0 - c, dy = x1 - c;
        ex[i] = xexp(-dx * dx / (2.0 * LSIG * LSIG));
        ey[i] = xexp(-dy * dy / (2.0 * LSIG * LSIG));
    }
    for (int i = 0; i < LP; i++) { sx += ex[i]; sy += ey[i]; }
    double z = 1.0 / (sx * sy);
    for (int i = 0; i < LP; i++) for (int j = 0; j < LP; j++) phi[i * LP + j] = ex[i] * ey[j] * z;
}
static inline void ll_pi(const double *restrict th, const double *restrict phi, double *restrict pi) {
    double l[NA] = {0}, mx, sum = 0.0;
    for (int j = 0; j < LF; j++) for (int a = 0; a < NA; a++) l[a] += phi[j] * th[j * NA + a];
    mx = l[0];
    for (int a = 1; a < NA; a++) mx = l[a] > mx ? l[a] : mx;
    for (int a = 0; a < NA; a++) pi[a] = xexp(l[a] - mx);
    for (int a = 0; a < NA; a++) sum += pi[a];
    for (int a = 0; a < NA; a++) pi[a] /= sum;
}

typedef struct { double *phi, *pi, *R; int32_t *a; } lbatch;
static lbatch lb_new(size_t N) {
    lbatch B;
    B.phi = malloc(sizeof(double) * LF * N); B.pi = malloc(sizeof(double) * NA * N);
    B.R = malloc(sizeof(double) * N); B.a = malloc(sizeof(int32_t) * N);
    return B;
}
static void lb_free(lbatch *B) { free(B->phi); free(B->pi); free(B->R); free(B->a); }

static void ll_rollout(const double *env, int H, const double *disc, double step, double goal_r, const double *dirs,
                       const double *th, int m, const double *U, lbatch *B) {
    int T = H + 1;
    double dx[NA], dy[NA];
    for (int a = 0; a < NA; a++) {
        dx[a] = step * (env[2] * dirs[2 * a] - env[3] * dirs[2 * a + 1]) + env[4];
        dy[a] = step * (env[3] * dirs[2 * a] + env[2] * dirs[2 * a + 1]) + env[5];
    }
    for (int j = 0; j < m; j++) {
        double p0 = env[6] + (env[7] - env[6]) * U[2 * j], p1 = env[8] + (env[9] - env[8]) * U[2 * j + 1];
        const double *u = U + 2 * m + (size_t)j * T;
        double *Rj = B->R + (size_t)j * T;
        for (int t = 0; t < T; t++) {
            size_t q = (size_t)j * T + t;
            ll_feat(p0, p1, B->phi + q * LF);
            ll_pi(th, B->phi + q * LF, B->pi + q * NA);
            double c = 0.0; int a = 0;
            for (int b = 0; b < NA; b++) { c += B->pi[q * NA + b]; a += u[t] > c; }
            if (a > NA - 1) a = NA - 1;
            B->a[q] = a;
            double gx = p0 - env[0], gy = p1 - env[1];
            Rj[t] = (gx * gx + gy * gy <= goal_r * goal_r) ? disc[t] : 0.0;
            p0 += dx[a]; p1 += dy[a];
            p0 = p0 < -1.0 ? -1.0 : p0 > 1.0 ? 1.0 : p0;
            p1 = p1 < -1.0 ? -1.0 : p1 > 1.0 ? 1.0 : p1;
        }
        for (int t = T - 2; t >= 0; t--) Rj[t] += Rj[t + 1];
    }
}
static inline void ll_add(const double *restrict phi, const double *restrict dl, double *restrict g) {
    for (int j = 0; j < LF; j++) for (int a = 0; a < NA; a++) g[j * NA + a] += phi[j] * dl[a];
}

API void ll_pg(const double *env, int H, const double *disc, double step, double goal_r, const double *dirs,
           const double *th, int m, const double *U, double *g) {
    size_t N = (size_t)m * (H + 1);
    lbatch B = lb_new(N);
    double dl[NA];
    ll_rollout(env, H, disc, step, goal_r, dirs, th, m, U, &B);
    memset(g, 0, sizeof(double) * LD);
    for (size_t q = 0; q < N; q++) {
        double w = B.R[q];
        if (w == 0.0) continue;
        for (int a = 0; a < NA; a++) dl[a] = -B.pi[q * NA + a] * w;
        dl[B.a[q]] += w;
        ll_add(B.phi + q * LF, dl, g);
    }
    for (int c = 0; c < LD; c++) g[c] /= m;
    lb_free(&B);
}

API void ll_hvp(const double *env, int H, const double *disc, double step, double goal_r, const double *dirs,
            const double *th, const double *v, int m, const double *U, int est, double *out) {
    int T = H + 1;
    size_t N = (size_t)m * T;
    lbatch B = lb_new(N);
    double *cc = malloc(sizeof(double) * T), *ld = malloc(sizeof(double) * (size_t)T * NA), dl[NA];
    ll_rollout(env, H, disc, step, goal_r, dirs, th, m, U, &B);
    memset(out, 0, sizeof(double) * LD);
    for (int j = 0; j < m; j++) {
        size_t q0 = (size_t)j * T;
        const double *Rj = B.R + q0;
        if (Rj[0] == 0.0) continue;
        double C = 0.0;
        for (int t = 0; t < T; t++) {
            const double *phi = B.phi + (q0 + t) * LF, *pi = B.pi + (q0 + t) * NA;
            double *l = ld + (size_t)t * NA, mean = 0.0;
            for (int a = 0; a < NA; a++) l[a] = 0.0;
            for (int i = 0; i < LF; i++) for (int a = 0; a < NA; a++) l[a] += phi[i] * v[i * NA + a];
            for (int a = 0; a < NA; a++) mean += pi[a] * l[a];
            for (int a = 0; a < NA; a++) l[a] -= mean;
            cc[t] = l[B.a[q0 + t]]; C += cc[t];
        }
        if (est == 1) {
            double run = 0.0, acc = 0.0;
            for (int t = 0; t < T; t++) { run += cc[t]; cc[t] = run; }
            for (int t = T - 1; t >= 0; t--) { acc += (Rj[t] - (t + 1 < T ? Rj[t + 1] : 0.0)) * cc[t]; cc[t] = acc; }
        }
        for (int t = 0; t < T; t++) {
            double R = Rj[t], w1 = est == 0 ? R * C : est == 1 ? cc[t] : R * cc[t];
            if (R == 0.0 && w1 == 0.0) continue;
            const double *pi = B.pi + (q0 + t) * NA, *l = ld + (size_t)t * NA;
            for (int a = 0; a < NA; a++) dl[a] = -pi[a] * w1 - R * pi[a] * l[a];
            dl[B.a[q0 + t]] += w1;
            ll_add(B.phi + (q0 + t) * LF, dl, out);
        }
    }
    for (int c = 0; c < LD; c++) out[c] /= m;
    free(cc); free(ld); lb_free(&B);
}

API void ll_value(const double *env, int H, const double *disc, double step, double goal_r, const double *dirs,
              const double *th, int m, const double *U, double *ret, double *succ) {
    int T = H + 1;
    lbatch B = lb_new((size_t)m * T);
    ll_rollout(env, H, disc, step, goal_r, dirs, th, m, U, &B);
    double r = 0.0, s = 0.0;
    for (int j = 0; j < m; j++) { r += B.R[(size_t)j * T]; s += B.R[(size_t)j * T] > 0.0; }
    *ret = r / m; *succ = s / m;
    lb_free(&B);
}
