# Jesús Fuentes Aguilar

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['mathtext.fontset'] = 'cm'
rcParams['font.size'] = 9

N = 4000
tau = 4 * np.pi
omega = np.pi / tau
beta0 = 4 * omega**2
t = np.linspace(0, tau, N)
dt = t[1] - t[0]

s = np.sin(2 * omega * t)
c = np.cos(2 * omega * t)

lam_upper = (1 + 1 / beta0) / 6
lam_lower = (-8 + np.sqrt(14)) / 10

print(f"tau = {tau/np.pi:.1f}pi,  omega = {omega:.4f},  beta0 = {beta0:.4f}")
print(f"Admissible lambda: [{lam_lower:.6f}, {lam_upper:.6f}]")


def theta_family(lam):
    fac = 1 + lam * s**2
    th = fac * s / (2 * omega)
    th_t = c * (1 + 3 * lam * s**2)
    th_tt = (4 * lam * omega * np.sin(6 * omega * t)
             - 2 * omega * s * (1 + lam * s**2))
    th_ttt = -4 * omega**2 * c * (27 * lam * s**2 - 6 * lam + 1)
    return th, th_t, th_tt, th_ttt


def compute_beta(th, th_t, th_tt, th_ttt):
    num = -(2 * th_tt * th - th_t**2 + 1)
    nz = np.abs(th) > 1e-13
    result = np.empty_like(th)
    result[nz] = num[nz] / th[nz]**2
    result[~nz] = -th_t[~nz] * th_ttt[~nz]
    return result


def compute_flux(beta_arr):
    b_clip = np.clip(beta_arr, -1, 1)
    return np.arccos(b_clip) / np.pi


def compute_rapidity(th, th_t, th_tt):
    b0 = beta0
    sqb = np.sqrt(b0)
    nz = np.abs(th) > 1e-13
    ut21 = np.empty_like(th)
    ut21[nz] = (th_t[nz]**2 - 1) / (sqb * th[nz])
    ut21[~nz] = 2 * th_tt[~nz] / sqb
    frob2 = 2 * th_t**2 + b0 * th**2 + ut21**2
    cosh2rho = np.maximum(frob2 / 2, 1.0)
    return 0.5 * np.arccosh(cosh2rho)


lambdas = [0, lam_upper / 2, lam_upper]
labels = [r'$\lambda = 0$', r'$\lambda = 5/12$', r'$\lambda = 5/6$']
styles = ['--', '-', '-']
widths = [3, 3, 3]
colors = ["#BAA390", "#B4CF8C", "#A3D0DA"]

profiles = []
for lam in lambdas:
    print(f"\nlambda = {lam:.4f}:")
    th, th_t, th_tt, th_ttt = theta_family(lam)
    b = compute_beta(th, th_t, th_tt, th_ttt)
    phi = compute_flux(b)
    rho = compute_rapidity(th, th_t, th_tt)
    profiles.append({'theta': th, 'beta': b, 'flux': phi, 'rho': rho})
    print(f"  beta range: [{np.min(b):.4f}, {np.max(b):.4f}]")
    print(f"  max rho: {np.max(rho):.4f}")


def style_ax(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_linewidth(2)
    ax.tick_params(left=False)
    ax.yaxis.grid(True, which="major", linestyle=":")
    ax.set_axisbelow(True)


fig, axes = plt.subplots(2, 2, figsize=(8, 4), sharex=True)
tnorm = t / tau

ax = axes[0, 0]
for i, (prof, lab) in enumerate(zip(profiles, labels)):
    ax.plot(tnorm, prof['theta'], ls=styles[i], lw=widths[i], color=colors[i], label=lab)
ax.set_ylabel(r'$\theta$', fontsize=12)
style_ax(ax)
ax.text(-0.15, 1.1, "a", fontsize=12, fontweight="bold", ha="left", va="top", transform=ax.transAxes)

ax = axes[0, 1]
for i, (prof, lab) in enumerate(zip(profiles, labels)):
    ax.plot(tnorm, prof['beta'], ls=styles[i], lw=widths[i], color=colors[i])
ax.set_ylabel(r'$\beta$', fontsize=12)
style_ax(ax)
ax.text(-0.15, 1.1, "b", fontsize=12, fontweight="bold", ha="left", va="top", transform=ax.transAxes)

ax = axes[1, 0]
for i, (prof, lab) in enumerate(zip(profiles, labels)):
    ax.plot(tnorm, prof['flux'], ls=styles[i], lw=widths[i], color=colors[i])
ax.set_ylabel(r'$\Phi_{\mathrm{ext}}/\Phi_0$', fontsize=12)
ax.set_xlabel(r'$t / \tau$', fontsize=12)
style_ax(ax)
ax.text(-0.15, 1.1, "c", fontsize=12, fontweight="bold", ha="left", va="top", transform=ax.transAxes)

ax = axes[1, 1]
for i, (prof, lab) in enumerate(zip(profiles, labels)):
    ax.plot(tnorm, prof['rho'], ls=styles[i], lw=widths[i], color=colors[i])
ax.set_ylabel(r'$\rho$', fontsize=12)
ax.set_xlabel(r'$t / \tau$', fontsize=12)
style_ax(ax)
ax.text(-0.15, 1.1, "d", fontsize=12, fontweight="bold", ha="left", va="top", transform=ax.transAxes)

for ax in axes.flat:
    ax.set_xlim(0, 1)

plt.tight_layout()
fig.subplots_adjust(bottom=0.18)
handles, leg_labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, leg_labels, loc="lower center", ncol=len(labels),
           fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.02))
plt.savefig('design.pdf', bbox_inches='tight')
print("\nSaved: design.pdf")
plt.show()
