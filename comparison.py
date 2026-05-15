# Jesús Fuentes Aguilar

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.family'] = 'serif'
rcParams['mathtext.fontset'] = 'cm'

widths = 3.5
fsize = 14
rcParams['font.size'] = fsize

trap = getattr(np, 'trapezoid', np.trapz)

N = 8000
tau = 4 * np.pi
omega = np.pi / tau
beta0 = 4 * omega**2
t = np.linspace(0, tau, N)

s2 = np.sin(2 * omega * t)
c2 = np.cos(2 * omega * t)
lam_upper = (1 + 1 / beta0) / 6


def theta_family(lam):
    fac = 1 + lam * s2**2
    th = fac * s2 / (2 * omega)
    th_t = c2 * (1 + 3 * lam * s2**2)
    th_tt = (4 * lam * omega * np.sin(6 * omega * t)
             - 2 * omega * s2 * (1 + lam * s2**2))
    return th, th_t, th_tt


def compute_rapidity_original(th, th_t, th_tt):
    nz = np.abs(th) > 1e-13
    u21 = np.empty_like(th)
    u21[nz] = (th_t[nz]**2 - 1) / th[nz]
    u21[~nz] = 2 * th_tt[~nz]
    frob2 = 2 * th_t**2 + th**2 + u21**2
    cosh2rho = np.maximum(frob2 / 2, 1.0)
    return 0.5 * np.arccosh(cosh2rho)


def compute_rapidity_natural(th, th_t, th_tt):
    sqb = np.sqrt(beta0)
    nz = np.abs(th) > 1e-13
    ut21 = np.empty_like(th)
    ut21[nz] = (th_t[nz]**2 - 1) / (sqb * th[nz])
    ut21[~nz] = 2 * th_tt[~nz] / sqb
    frob2 = 2 * th_t**2 + beta0 * th**2 + ut21**2
    cosh2rho = np.maximum(frob2 / 2, 1.0)
    return 0.5 * np.arccosh(cosh2rho)


def open_system_qfi(lam, sig, kappa, squeeze_s=0.0):
    th, th_t, th_tt = theta_family(lam)

    w = np.exp(-kappa * (tau - t) / 2)
    alpha_k = trap(sig * w * th_t, t)
    gamma_k = trap(sig * w * th, t)
    delta = np.array([-gamma_k, alpha_k])

    if kappa < 1e-14 and squeeze_s < 1e-14:
        return 2 * np.dot(delta, delta)

    nz = np.abs(th) > 1e-13
    u21 = np.empty_like(th)
    u21[nz] = (th_t[nz]**2 - 1) / th[nz]
    u21[~nz] = 2 * th_tt[~nz]

    a11 = th_t**2 + u21**2
    a12 = th_t * th + u21 * th_t
    a22 = th**2 + th_t**2
    det_uTu = a11 * a22 - a12**2

    m11 = a22 / det_uTu
    m12 = -a12 / det_uTu
    m22 = a11 / det_uTu

    ew = np.exp(-kappa * (tau - t))
    G11 = 0.5 + (kappa / 2) * trap(ew * (m11 - 1), t)
    G12 = (kappa / 2) * trap(ew * m12, t)
    G22 = 0.5 + (kappa / 2) * trap(ew * (m22 - 1), t)

    if abs(squeeze_s) > 1e-14:
        e_kt = np.exp(-kappa * tau)
        G11 += e_kt * 0.5 * (np.exp(-2 * squeeze_s) - 1)
        G22 += e_kt * 0.5 * (np.exp(2 * squeeze_s) - 1)

    det_G = G11 * G22 - G12**2
    Ginv11 = G22 / det_G
    Ginv12 = -G12 / det_G
    Ginv22 = G11 / det_G

    F = delta[0]**2 * Ginv11 + 2 * delta[0] * delta[1] * Ginv12 + delta[1]**2 * Ginv22
    return max(F, 0.0)


s_res = np.sin(2 * omega * t)

th_max, th_t_max, th_tt_max = theta_family(lam_upper)
rho_nat = compute_rapidity_natural(th_max, th_t_max, th_tt_max)
rho_star = np.max(rho_nat)
dB_9 = 10 * np.log10(np.exp(2 * rho_star))
print(f"Loop lambda=5/6: rho* = {rho_star:.4f}, e^{{2rho*}} = {np.exp(2*rho_star):.2f} ({dB_9:.1f} dB)")

s_9dB = rho_star
s_20dB = np.log(10)
print(f"s_9dB  = {s_9dB:.4f} ({10*np.log10(np.exp(2*s_9dB)):.1f} dB)")
print(f"s_20dB = {s_20dB:.4f} ({10*np.log10(np.exp(2*s_20dB)):.1f} dB)")


def style_ax(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_linewidth(2)
    ax.tick_params(left=False, labelsize=fsize)
    ax.yaxis.grid(True, which="major", linestyle=":")
    ax.set_axisbelow(True)


def panel_label(ax, label):
    ax.text(-0.15, 1.1, label, fontsize=fsize+4, fontweight="bold",
            ha="left", va="top", transform=ax.transAxes, fontfamily="Arial")


kappa_tau_arr = np.linspace(0, 1.5, 200)

F_loop = np.empty_like(kappa_tau_arr)
F_ram = np.empty_like(kappa_tau_arr)
F_sq9 = np.empty_like(kappa_tau_arr)
F_sq20 = np.empty_like(kappa_tau_arr)

for i, kt in enumerate(kappa_tau_arr):
    kappa = kt / tau if kt > 1e-14 else 0.0
    F_loop[i] = open_system_qfi(lam_upper, s_res, kappa)
    F_ram[i] = open_system_qfi(0, s_res, kappa)
    F_sq9[i] = open_system_qfi(0, s_res, kappa, squeeze_s=s_9dB)
    F_sq20[i] = open_system_qfi(0, s_res, kappa, squeeze_s=s_20dB)

ratio_loop = F_loop / F_ram
ratio_sq9 = F_sq9 / F_ram
ratio_sq20 = F_sq20 / F_ram


def find_crossover(r1, r2, x):
    diff = r1 - r2
    idx = np.where(np.diff(np.sign(diff)))[0]
    return x[idx[0]] if len(idx) > 0 else float('nan')


kt_cross9 = find_crossover(ratio_loop, ratio_sq9, kappa_tau_arr)
kt_cross20 = find_crossover(ratio_loop, ratio_sq20, kappa_tau_arr)
print(f"\nCrossover kappa*tau (loop vs sq 9dB):  {kt_cross9:.3f}")
print(f"Crossover kappa*tau (loop vs sq 20dB): {kt_cross20:.3f}")
print(f"Enhancement at kappa=0:  loop={ratio_loop[0]:.3f}  sq9={ratio_sq9[0]:.3f}  sq20={ratio_sq20[0]:.3f}")

kt_ref = 0.1
kappa_ref = kt_ref / tau
F_loop_ref = open_system_qfi(lam_upper, s_res, kappa_ref)
F_ram_ref = open_system_qfi(0, s_res, kappa_ref)
F_sq9_ref = open_system_qfi(0, s_res, kappa_ref, squeeze_s=s_9dB)
F_sq20_ref = open_system_qfi(0, s_res, kappa_ref, squeeze_s=s_20dB)

tprep = np.linspace(0, 3 * tau, 200)

rate_loop = (F_loop_ref / tau) / (F_ram_ref / tau)
rate_sq9 = (F_sq9_ref / (tau + tprep)) / (F_ram_ref / tau)
rate_sq20 = (F_sq20_ref / (tau + tprep)) / (F_ram_ref / tau)

colors_comp = {"loop": "#BAA390", "sq9": "#B4CF8C", "sq20": "#A3D0DA"}

fig1, axes1 = plt.subplots(1, 2, figsize=(8.0, 4.0))

ax = axes1[0]
ax.semilogy(kappa_tau_arr, ratio_loop, '-', color=colors_comp["loop"], lw=widths,
            label=r'Loop ($\lambda\!=\!5/6$)')
ax.semilogy(kappa_tau_arr, ratio_sq9, '--', color=colors_comp["sq9"], lw=widths,
            label=r'Sq. Ramsey (9 dB)')
ax.semilogy(kappa_tau_arr, ratio_sq20, ':', color=colors_comp["sq20"], lw=widths,
            label=r'Sq. Ramsey (20 dB)')
ax.axhline(1, ls=':', color='gray', lw=0.5)
ax.set_xlabel(r'$\kappa\tau$', fontsize=fsize)
ax.set_ylabel(r'$\mathcal{F}/\mathcal{F}_{\mathrm{Ramsey}}$', fontsize=fsize)
ax.set_xlim(0, 1.5)
ax.set_ylim(0.5, 200)
style_ax(ax)
panel_label(ax, "a")

ax = axes1[1]
ax.axhline(rate_loop, ls='-', color=colors_comp["loop"], lw=widths)
ax.plot(tprep / tau, rate_sq9, '--', color=colors_comp["sq9"], lw=widths)
ax.plot(tprep / tau, rate_sq20, ':', color=colors_comp["sq20"], lw=widths)
ax.axhline(1, ls=':', color='gray', lw=0.5)
ax.set_xlabel(r'$t_{\mathrm{prep}}/\tau$', fontsize=fsize)
ax.set_ylabel(r'QFI rate / Ramsey rate', fontsize=fsize)
ax.set_xlim(0, 3)
ax.set_ylim(0, None)
style_ax(ax)
panel_label(ax, "b")

fig1.tight_layout()
fig1.subplots_adjust(bottom=0.28)
fig1.legend(*axes1[0].get_legend_handles_labels(), loc="lower center",
            ncol=3, fontsize=fsize, frameon=False,
            bbox_to_anchor=(0.5, -0.02))
fig1.savefig('comparison.pdf', bbox_inches='tight')
print("\nSaved: comparison.pdf")

n_lam = 200
lam_arr = np.linspace(0, lam_upper, n_lam)
s_ref = np.sin(2 * omega * t)

enh_exact = np.empty(n_lam)
enh_bound = np.empty(n_lam)

th0, th0_t, _ = theta_family(0.0)
F0 = 2 * (trap(s_ref * th0_t, t)**2 + trap(s_ref * th0, t)**2)

for i, lam in enumerate(lam_arr):
    th, th_t, th_tt = theta_family(lam)
    rho = compute_rapidity_original(th, th_t, th_tt)
    alpha = trap(s_ref * th_t, t)
    gamma = trap(s_ref * th, t)
    enh_exact[i] = 2 * (alpha**2 + gamma**2) / F0
    enh_bound[i] = trap(np.exp(2 * rho), t) / tau

colors_bound = {"exact": "#B4CF8C", "rapidity": "#A3D0DA"}

fig2, ax = plt.subplots(figsize=(5, 4))
ax.plot(lam_arr, enh_exact, '-', color=colors_bound["exact"], lw=widths,
        label=r'Exact $\mathcal{F}_{\mathrm{vac}}(\lambda)/\mathcal{F}_{\mathrm{vac}}(0)$')
ax.plot(lam_arr, enh_bound, ':', color=colors_bound["rapidity"], lw=widths,
        label=r'Rapidity ceiling $\int \, \mathrm{d}t\,e^{2\rho}/\tau$')
ax.axhline(1, ls=':', color='gray', lw=0.6)
ax.axvline(lam_upper, ls=':', color='gray', lw=0.6)

ax.plot([lam_upper], [enh_exact[-1]], 'o', color=colors_bound["exact"], ms=5)
ax.plot([lam_upper], [enh_bound[-1]], 'o', color=colors_bound["rapidity"], ms=5)

ax.annotate(rf'${enh_exact[-1]:.2f}\times$', xy=(lam_upper, enh_exact[-1]),
            xytext=(-5, 2), textcoords='offset points', fontsize=fsize-4,
            color=colors_bound["exact"], ha='right', fontweight='bold')

ax.annotate(rf'${enh_bound[-1]:.2f}\times$', xy=(lam_upper, enh_bound[-1]),
            xytext=(-5, 2), textcoords='offset points', fontsize=fsize-4,
            color=colors_bound["rapidity"], ha='right', fontweight='bold')

ax.set_xlabel(r'$\lambda$', fontsize=fsize-4)
ax.set_ylabel(r'Enhancement over $\lambda\!=\!0$', fontsize=fsize-4)
ax.set_xlim(0, lam_upper * 1.02)
ax.set_ylim(0.8, None)
style_ax(ax)
ax.tick_params(axis='x', labelsize=fsize-4)
ax.tick_params(axis='y', labelsize=fsize-4)
ax.legend(loc='upper left', fontsize=fsize-4, frameon=False)

fig2.tight_layout()
fig2.savefig('bound.pdf', bbox_inches='tight')
print("Saved: bound.pdf")

print(f"\nEnhancement at lambda=5/6: exact = {enh_exact[-1]:.3f}, "
      f"ceiling = {enh_bound[-1]:.3f}, ratio = {enh_exact[-1]/enh_bound[-1]:.3f}")

for label, sig in [("sin(2wt)", np.sin(2*omega*t)), ("cos(2wt)", np.cos(2*omega*t))]:
    th, th_t, th_tt = theta_family(lam_upper)
    rho = compute_rapidity_original(th, th_t, th_tt)
    alpha = trap(sig * th_t, t)
    gamma = trap(sig * th, t)
    Fe = 2 * (alpha**2 + gamma**2)
    se = trap(sig**2, t)
    Fr = 2 * se * trap(th_t**2 + th**2, t)
    Fb = 2 * se * trap(np.exp(2 * rho), t)
    print(f"  s={label}: exact/row-norm={Fe/Fr:.2f}, exact/rapidity={Fe/Fb:.2f}")

plt.show()
