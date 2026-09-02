import numpy as np
import matplotlib.pyplot as plt
from style import *
from loopkit import *

tau = 4*np.pi; w = np.pi/tau; b0 = 4*w**2
lam_lo = (np.sqrt(14)-8)/10; lam_hi = (1 + 1/b0)/6

def th_of(sig, l):
    x = 2*w*sig; s = np.sin(x); return (s + l*s**3)/(2*w)

# FIG 4
lams = [0.0, -0.20, lam_lo]; sty = ['-', '--', '-.']
nm = [r'$\lambda=0$', r'$\lambda=-0.2$', r'$\lambda=-0.426$']
fig, ax = plt.subplots(2, 2, figsize=(TW, 3.9))
ax = ax.ravel()
sig = np.linspace(0, tau, 1200); t = np.linspace(0, tau, 1600)
for i, l in enumerate(lams):
    ax[0].plot(sig/np.pi, th_of(sig, l), sty[i], color=C[i], label=nm[i])
    b = poly_beta(l, tau)(t)
    ax[1].plot(t/np.pi, b, sty[i], color=C[i])
    ax[2].plot(t/np.pi, np.arccos(np.clip(b, -1, 1))/np.pi, sty[i], color=C[i])
    ts, us = smooth_u(poly_beta(l, tau), tau, n=1600)
    ax[3].plot(ts/np.pi, rho_lab(us), sty[i], color=C[i])
for a, xl, yl in zip(ax, [r'$\sigma/\pi$', r'$t/\pi$', r'$t/\pi$', r'$t/\pi$'],
                     [r'$\theta$', r'$\beta$', r'$\Phi_{\rm ext}/\Phi_0$', r'$\rho$']):
    rec(a); a.set_xlabel(xl, color=INK, labelpad=1); a.set_ylabel(yl, color=INK, labelpad=2)
for k, s in enumerate('abcd'):
    panel(ax[k], s, dx=-0.20, dy=1.16)
ax[1].axhline(1, color=MUT, ls=':', lw=0.8); ax[1].axhline(-1, color=MUT, ls=':', lw=0.8)
ax[0].legend(loc='upper right', handlelength=1.6, borderaxespad=0.2)
fig.subplots_adjust(left=0.115, right=0.985, top=0.95, bottom=0.115, wspace=0.34, hspace=0.55)
save(fig, 'design')

# FIG 5
lv = np.linspace(lam_lo, lam_hi, 60); sh = []; rp = []
ts0, u0 = smooth_u(poly_beta(0.0, tau), tau, n=3000)
ref = 2*np.linalg.eigvalsh(gram(ts0, u0)).max()
for l in lv:
    ts, us = smooth_u(poly_beta(l, tau), tau, n=3000)
    a, _, c = bounds(ts, us, 1.0); sh.append(a/ref); rp.append(c/ref)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(TW, 2.35))
a1.plot(lv, rp, '--', color=C[1], label='rapidity ceiling')
a1.plot(lv, sh, '-', color=C[0], label='sharp bound')
a1.axhline(1, color=MUT, ls=':', lw=0.8); a1.axvline(0, color=MUT, ls=':', lw=0.8)
a1.plot([lam_lo], [sh[0]], 'o', ms=4, color=C[0], zorder=5)
a1.annotate(f'{sh[0]:.2f}', (lam_lo, sh[0]), textcoords='offset points',
            xytext=(8, 2), fontsize=SMALL, color=INK)
a1.set_xticks([-0.4, 0.0, 0.4, 0.8])
a1.set_ylim(0.55, 3.15)
rec(a1); a1.set_xlabel(r'$\lambda$', color=INK, labelpad=1)
a1.set_ylabel(r'ratio to $\lambda=0$', color=INK, labelpad=2)
a1.legend(loc='upper right', handlelength=1.6, borderaxespad=0.2)
panel(a1, 'a')

kt2 = np.logspace(-4, np.log10(1.5), 50)
for l, cc, nm3 in [(0.0, C[1], r'$\lambda=0$'), (-0.2, C[2], r'$\lambda=-0.2$'),
                   (lam_lo, C[0], r'$\lambda=-0.426$')]:
    ts, us = smooth_u(poly_beta(l, tau), tau, n=3000); sg = best_signal(ts, us)
    mn = []; ck = []
    for k in kt2:
        o = open_system(ts, us, sg, k/tau); mn.append(o['minev']); ck.append(o['c'])
    a2.semilogx(kt2, mn, '-', color=cc, lw=1.5, label=nm3)
    a2.semilogx(kt2, ck, color=cc, lw=1.1, ls=(0, (1.5, 1.5)))
a2.axhline(0.5, color=MUT, ls=':', lw=0.8)
a2.axvline(1e-4, color=MUT, ls='-', lw=0.7, alpha=0.6)
a2.annotate('device', (1.3e-4, 0.53), fontsize=SMALL, color=MUT)
a2.set_ylim(0.25, 0.56)
rec(a2); a2.set_xlabel(r'$\kappa\tau$', color=INK, labelpad=1)
a2.set_ylabel('quadrature noise', color=INK, labelpad=2)
a2.legend(loc='lower left', handlelength=1.6, borderaxespad=0.2)
panel(a2, 'b')
fig.subplots_adjust(left=0.105, right=0.985, top=0.90, bottom=0.20, wspace=0.36)
save(fig, 'bound')

# FIG 6
def openF(ts, us, sg, k, sq=0.0):
    T = ts[-1]; M = np.linalg.inv(np.einsum('tji,tjk->tik', us, us))
    wg = np.exp(-k*(T-ts))
    G = np.exp(-k*T)*(0.5*np.eye(2) + (0.5*np.diag([np.exp(-2*sq)-1, np.exp(2*sq)-1])
                                       if sq > 0 else 0)) \
        + 0.5*k*trap(wg[:, None, None]*M, ts, axis=0)
    ak = trap(np.exp(-k*(T-ts)/2)*sg*us[:, 0, 0], ts)
    gk = trap(np.exp(-k*(T-ts)/2)*sg*us[:, 0, 1], ts)
    d = np.array([gk, -ak]); return float(d@np.linalg.solve(G, d))
tsP, uP = smooth_u(poly_beta(0.0, tau), tau, n=3000); sP = best_signal(tsP, uP)
tsL, uL = smooth_u(poly_beta(lam_lo, tau), tau, n=3000); sL = best_signal(tsL, uL)
s9, s20 = np.log(10**(9/20)), np.log(10**(20/20))
kt = np.linspace(1e-4, 1.5, 90)
R = np.array([[openF(tsL, uL, sL, k/tau)/openF(tsP, uP, sP, k/tau),
               openF(tsP, uP, sP, k/tau, s9)/openF(tsP, uP, sP, k/tau),
               openF(tsP, uP, sP, k/tau, s20)/openF(tsP, uP, sP, k/tau)] for k in kt])
fig, (b1, b2) = plt.subplots(1, 2, figsize=(TW, 2.35))
for j, (nm2, st, cc) in enumerate([('loop', '-', C[0]), ('9 dB', '--', C[3]),
                                   ('20 dB', ':', C[2])]):
    b1.plot(kt, R[:, j], st, color=cc, label=nm2)
b1.axhline(1, color=MUT, ls=':', lw=0.8)
b1.annotate('Ramsey', (1.05, 0.72), fontsize=SMALL, color=MUT)
b1.set_ylim(0.6, 160); b1.set_yscale('log')
b1.set_yticks([1, 10, 100]); b1.set_yticklabels(['1', '10', '100']); b1.minorticks_off()
rec(b1); b1.set_xlabel(r'$\kappa\tau$', color=INK, labelpad=1)
b1.set_ylabel(r'$\mathcal{F}/\mathcal{F}_{\rm Ramsey}$', color=INK, labelpad=2)
b1.legend(loc='upper right', handlelength=1.6, borderaxespad=0.2)
panel(b1, 'a')
k0 = 0.1/tau; FL = openF(tsL, uL, sL, k0); FR = openF(tsP, uP, sP, k0)
tp = np.linspace(0, 3, 200)
b2.plot(tp, np.full_like(tp, FL/FR), '-', color=C[0], label='loop')
for sqv, st, cc, nm2 in [(s9, '--', C[3], '9 dB'), (s20, ':', C[2], '20 dB')]:
    F = openF(tsP, uP, sP, k0, sqv); b2.plot(tp, (F/FR)/(1+tp), st, color=cc, label=nm2)
    x = F/FL - 1; b2.plot([x], [FL/FR], 'o', ms=4, color=cc, zorder=5)
    b2.annotate(f'{x:.2f}' + r'$\tau$', (x, FL/FR), textcoords='offset points',
                xytext=(4, 6), fontsize=SMALL, color=INK)
b2.set_yscale('log')
b2.set_yticks([1, 2, 3, 4]); b2.set_yticklabels(['1', '2', '3', '4'])
b2.minorticks_off()
rec(b2); b2.set_xlabel(r'$t_{\rm prep}/\tau$', color=INK, labelpad=1)
b2.set_ylabel('rate / Ramsey rate', color=INK, labelpad=2)
b2.legend(loc='upper right', handlelength=1.6, borderaxespad=0.2)
panel(b2, 'b')
fig.subplots_adjust(left=0.105, right=0.985, top=0.90, bottom=0.20, wspace=0.36)
save(fig, 'comparison')
