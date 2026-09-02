import numpy as np
from scipy.integrate import solve_ivp

trap = np.trapezoid


def smooth_u(beta_fn, T, n=4001):
    """Propagator u(t,t0) on [0,T] for a smooth elastic coefficient."""
    ts = np.linspace(0, T, n)

    def rhs(t, y):
        b = float(beta_fn(t))
        return np.array([y[2], y[3], -b*y[0], -b*y[1]])

    s = solve_ivp(rhs, [0, T], np.eye(2).ravel(), t_eval=ts,
                  rtol=1e-12, atol=1e-14, method='DOP853')
    return ts, s.y.T.reshape(-1, 2, 2)


def poly_beta(lam, tau):
    """beta(t) on [0,tau] for the degree-one family theta = (1 + lam sin^2)theta_0."""
    wv = np.pi/tau

    def b(t):
        x = 2*wv*(2*(np.asarray(t, float) - tau/2))
        s, c = np.sin(x), np.cos(x)
        T = (s + lam*s**3)/(2*wv)
        D1 = c*(1 + 3*lam*s**2)
        D2 = 2*wv*(-s - 3*lam*s**3 + 6*lam*s*c**2)
        D3 = (2*wv)**2*(-c - 21*lam*s**2*c + 6*lam*c**3)
        sm = np.abs(T) < 1e-6
        return np.where(sm, -D1*D3, -(2*D2*T - D1**2 + 1.0)/np.where(sm, 1.0, T)**2)
    return b


def gram(ts, us):
    u11, u12 = us[:, 0, 0], us[:, 0, 1]
    return np.array([[trap(u11*u11, ts), trap(u11*u12, ts)],
                     [trap(u11*u12, ts), trap(u12*u12, ts)]])


def rho_lab(us):
    return np.log(np.linalg.svd(us, compute_uv=False)[:, 0])


def bounds(ts, us, s2):
    """Sharp, row-norm and rapidity upper bounds on F for signal energy s2."""
    G = gram(ts, us)
    r = rho_lab(us)
    return (2*s2*np.linalg.eigvalsh(G).max(),
            2*s2*np.trace(G),
            2*s2*trap(np.exp(2*r), ts))


def best_signal(ts, us):
    """Unit-energy signal that saturates the sharp bound."""
    ev, V = np.linalg.eigh(gram(ts, us))
    v = V[:, -1]
    f = v[0]*us[:, 0, 0] + v[1]*us[:, 0, 1]
    return f/np.sqrt(trap(f*f, ts))


def open_system(ts, us, sig, kappa):
    T = ts[-1]
    M = np.linalg.inv(np.einsum('tji,tjk->tik', us, us))
    wgt = np.exp(-kappa*(T - ts))
    G_T = 0.5*np.exp(-kappa*T)*np.eye(2) + 0.5*kappa*trap(wgt[:, None, None]*M, ts, axis=0)
    ak = trap(np.exp(-kappa*(T-ts)/2)*sig*us[:, 0, 0], ts)
    gk = trap(np.exp(-kappa*(T-ts)/2)*sig*us[:, 0, 1], ts)
    d = np.array([gk, -ak])
    r = rho_lab(us)
    return dict(F=float(d @ np.linalg.solve(G_T, d)), G_T=G_T,
                c=0.5*np.exp(-kappa*T) + 0.5*kappa*trap(wgt*np.exp(-2*r), ts),
                eta=kappa*trap(np.cosh(2*r) - 1, ts),
                minev=float(np.linalg.eigvalsh(G_T).min()))
