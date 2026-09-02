import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle, Polygon
import matplotlib.pyplot as plt
from style import *
from loopkit import smooth_u, poly_beta, rho_lab, best_signal
trap = np.trapezoid

tau = 4*np.pi; w = np.pi/tau; b0 = 4*w**2; lam = (np.sqrt(14)-8)/10
tsL, uL = smooth_u(poly_beta(lam, tau), tau, n=3000); sL = best_signal(tsL, uL)
tsR, uR = smooth_u(poly_beta(0.0, tau), tau, n=3000); sR = best_signal(tsR, uR)
def resp(ts, us, sg):
    a = trap(sg*us[:, 0, 0], ts); g = trap(sg*us[:, 0, 1], ts); return np.array([g, -a])
dL, dR = resp(tsL, uL, sL), resp(tsR, uR, sR)
rL = rho_lab(uL); ipk = int(np.argmax(rL)); rho_star = rL[ipk]
ratio = np.linalg.norm(dL)/np.linalg.norm(dR)
sq = np.log(10**(9/20))
DL = np.array([3.0, 0.0]); DR = DL/ratio
G_sq = 0.5*np.diag([np.exp(-2*sq), np.exp(2*sq)])
def rot(t, G):
    wv = np.sqrt(b0); c, s_ = np.cos(wv*t), np.sin(wv*t)
    R = np.array([[c, s_], [-s_, c]]); return R@G@R.T

fig = plt.figure(figsize=(TW, 4.6))
LFT, RGT, WS = 0.085, 0.995, 0.20
gsA = fig.add_gridspec(1, 4, left=LFT, right=RGT, top=0.738, bottom=0.520,
                       width_ratios=[1.2, 1, 1, 1], wspace=WS)
gsB = fig.add_gridspec(1, 4, left=LFT, right=RGT, top=0.400, bottom=0.182,
                       width_ratios=[1.2, 1, 1, 1], wspace=WS)
LIM = 4.4

def wigner(ax, G, d, cmap='Blues', note=None):
    x = np.linspace(-LIM, LIM, 260); X, P = np.meshgrid(x, x)
    Gi = np.linalg.inv(G); dx, dp = X-d[0], P-d[1]
    W = np.exp(-0.5*(Gi[0, 0]*dx**2 + 2*Gi[0, 1]*dx*dp + Gi[1, 1]*dp**2))
    ax.contourf(X, P, W, levels=14, cmap=cmap)
    ax.contour(X, P, W, levels=[np.exp(-0.5)], colors=[INK], linewidths=0.7)
    th = np.linspace(0, 2*np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), ls=':', lw=0.9, color=MUT)
    if np.linalg.norm(d) > 1e-9:
        ax.add_patch(FancyArrowPatch((0, 0), tuple(d), arrowstyle='-|>',
                                     mutation_scale=9, lw=1.3, color=VERM, zorder=6))
    if note:
        ax.text(0.05, 0.93, note, transform=ax.transAxes, fontsize=SMALL,
                color=INK, va='top')
    ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(MUT)

def ctrl(ax):
    rec(ax)
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_xlabel(r'$t/\tau$', color=INK, labelpad=1)
    ax.set_ylabel(r'$\beta$', color=INK, labelpad=1)
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.45, 1.45)

# the device
dv = fig.add_axes([0.175, 0.775, 0.65, 0.220]); dv.set_axis_off()
dv.set_xlim(0, 11); dv.set_ylim(0, 3.1); dv.set_aspect('equal')
def wire(x0, y0, x1, y1):
    dv.plot([x0, x1], [y0, y1], color=INK, lw=1.0, solid_capstyle='round')
def cross(x, y, h=0.26):
    dv.add_patch(Rectangle((x-h, y-h), 2*h, 2*h, fill=False, ec=INK, lw=0.8))
    wire(x-h, y-h, x+h, y+h); wire(x-h, y+h, x+h, y-h)
dv.add_patch(FancyArrowPatch((0.15, 1.8), (1.4, 1.8), arrowstyle='-|>',
                             mutation_scale=9, lw=1.0, color=INK))
dv.text(0.15, 2.05, 'pump', fontsize=SMALL, color=MUT)
wire(1.4, 1.8, 1.8, 1.8)
wire(1.8, 1.0, 1.8, 2.6); wire(3.5, 1.0, 3.5, 2.6)
wire(1.8, 2.6, 3.5, 2.6); wire(1.8, 1.0, 3.5, 1.0)
cross(2.65, 2.6); cross(2.65, 1.0)
dv.add_patch(FancyArrowPatch((2.15, 0.25), (2.15, 1.55), arrowstyle='-|>',
                             mutation_scale=9, lw=1.0, color=BLUE))
dv.text(2.45, 0.12, r'$\Phi_{\rm ext}(t)$', fontsize=SMALL, color=BLUE)
wire(3.5, 1.8, 6.3, 1.8)
dv.add_patch(FancyArrowPatch((5.7, 2.95), (4.95, 2.05), arrowstyle='-|>',
                             mutation_scale=9, lw=1.0, color=VERM))
dv.text(5.8, 2.75, r'$\varepsilon s$', fontsize=BODY, color=VERM)
dv.add_patch(Circle((6.62, 1.8), 0.32, fill=False, ec=INK, lw=0.9))
wire(6.39, 1.57, 6.85, 2.03); wire(6.39, 2.03, 6.85, 1.57)
dv.add_patch(FancyArrowPatch((6.62, 0.65), (6.62, 1.42), arrowstyle='-|>',
                             mutation_scale=9, lw=1.0, color=INK))
dv.text(6.95, 0.55, 'local oscillator', fontsize=SMALL, color=MUT)
wire(6.94, 1.8, 7.85, 1.8)
dv.add_patch(Polygon([[7.85, 1.35], [7.85, 2.25], [8.60, 1.8]], closed=True,
                     fc=INK, ec=INK))
dv.text(8.80, 1.66, 'homodyne', fontsize=SMALL, color=MUT)

# row A
a0 = fig.add_subplot(gsA[0]); tp = 1.0
t1 = np.linspace(-tp, 0, 400); t2 = np.linspace(0, 1, 300)
a0.add_patch(Rectangle((-tp, -1.45), tp, 2.9, facecolor='#f2e9f5', edgecolor='none', zorder=0))
a0.plot(t1, b0 + 0.7*np.sin(np.pi*t1/tp)**2*np.sin(6*np.pi*t1), color=PURPLE, lw=1.2)
a0.plot(t2, np.full_like(t2, b0), color=PURPLE)
a0.axhline(0, color=MUT, lw=0.6)
a0.annotate('', xy=(0, -1.12), xytext=(-tp, -1.12),
            arrowprops=dict(arrowstyle='<->', color=PURPLE, lw=1.0))
a0.text(-tp/2, -1.02, r'$t_{\rm prep}$', ha='center', fontsize=SMALL, color=PURPLE)
ctrl(a0)
for j, (G, d, note) in enumerate([(G_sq, [0, 0], '9 dB'),
                                  (rot(tau/8, G_sq), [0, 0], None),
                                  (G_sq, DR, None)]):
    wigner(fig.add_subplot(gsA[j+1]), G, d, cmap='Purples', note=note)

# row B
b1 = fig.add_subplot(gsB[0]); bt = poly_beta(lam, tau)(tsL)
b1.plot(tsL/tau, bt, color=BLUE)
b1.axhline(0, color=MUT, lw=0.6)
for y in (1, -1):
    b1.axhline(y, color=MUT, ls=':', lw=0.8)
b1.fill_between(tsL/tau, bt, 0, where=bt < 0, color=BLUE, alpha=0.13, lw=0)
ctrl(b1)
wigner(fig.add_subplot(gsB[1]), 0.5*np.eye(2), [0, 0])
wigner(fig.add_subplot(gsB[2]), 0.5*uL[ipk]@uL[ipk].T, [0, 0],
       note=r'$\rho_{*}=1.31$')
wigner(fig.add_subplot(gsB[3]), 0.5*np.eye(2), DL, note=r'$\times 1.47$')

# headings
for x, txt in zip((0.198, 0.445, 0.673, 0.901),
                  (r'control $\beta(t)$', 'start', 'mid cycle', 'measurement')):
    fig.text(x, 0.752, txt, ha='center', fontsize=SMALL, color=MUT)
def flow(x, y):
    fig.add_artist(FancyArrowPatch((x-0.016, y), (x+0.016, y), transform=fig.transFigure,
                   arrowstyle='-|>', mutation_scale=9, lw=1.0, color=MUT))
for y in (0.629, 0.291):
    for x in (0.331, 0.559, 0.787):
        flow(x, y)
fpanel(fig, 'a', 0.006, 0.740)
fpanel(fig, 'b', 0.006, 0.402)
for y, cc, txt in ((0.462, PURPLE, r'prepare again, paying $t_{\rm prep}$'),
                   (0.124, BLUE, 'repeat at once, nothing to reset')):
    fig.add_artist(FancyArrowPatch((0.965, y), (0.40, y), transform=fig.transFigure,
                   arrowstyle='-|>', mutation_scale=9, lw=0.9, color=cc, ls=(0, (4, 3))))
    fig.text(0.685, y-0.033, txt, ha='center', fontsize=SMALL, color=cc)
save(fig, 'concept')
