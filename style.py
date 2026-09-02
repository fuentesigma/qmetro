import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

TW = 5.15                                   # journal text width, inches (372 pt)
INK, MUT, GRID = '#222222', '#6f6f6f', '#cfcfcf'
BLUE, VERM, GREEN, PURPLE = '#0072B2', '#D55E00', '#009E73', '#7B3294'
C = [BLUE, VERM, GREEN, PURPLE]
BODY, TICK, SMALL, PANEL = 10, 9, 9, 8.5

rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': BODY, 'axes.labelsize': BODY, 'axes.titlesize': SMALL,
    'xtick.labelsize': TICK, 'ytick.labelsize': TICK, 'legend.fontsize': SMALL,
    'axes.linewidth': 0.8, 'lines.linewidth': 1.5, 'legend.frameon': False,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.major.size': 3, 'ytick.major.size': 3,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})


def rec(ax, grid=True):
    ax.spines[['top', 'right']].set_visible(False)
    for sp in ax.spines.values():
        sp.set_color(MUT)
    ax.tick_params(colors=MUT, labelsize=TICK, width=0.8, pad=2)
    for lb in ax.get_xticklabels() + ax.get_yticklabels():
        lb.set_color(INK)
    if grid:
        ax.grid(True, ls=':', lw=0.6, color=GRID)
        ax.set_axisbelow(True)


def panel(ax, letter, dx=-0.185, dy=1.14):
    ax.text(dx, dy, letter.lower(), transform=ax.transAxes, fontsize=PANEL,
            fontweight='bold', color=INK, va='top', ha='left')


def fpanel(fig, letter, x, y):
    fig.text(x, y, letter.lower(), fontsize=PANEL, fontweight='bold',
             color=INK, va='top', ha='left')


def save(fig, name):
    fig.savefig(name + '.pdf')
    fig.savefig(name + '.png', dpi=200)
    plt.close(fig)
