"""Default plot configurations."""

from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def parse_arguments(def_fname, def_simdir, desc, supp=False):
    """Read input."""
    cwd = Path.cwd()
    if supp is False:
        parent_simdir = 'simulations'
    else:
        parent_simdir = 'supp_simulations'
    simdir_path = cwd.parent / parent_simdir / def_simdir
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('-fname', '--filename', default=def_fname, help='Filename of figure')
    parser.add_argument('-sd', '--simdir', default=f'{str(simdir_path)}', help='Directory of simulations')
    args = parser.parse_args()
    return args

def use_tex():
    """Use serif format."""
    plt.rcParams['text.usetex'] = True
    plt.rcParams['text.latex.preamble'] = r'\usepackage{amsfonts}'
    plt.rcParams['font.family'] = 'serif'

def create_legends(ax, handles, args=None):
    """Generate legend."""
    if args is None:
        bbox_to_anchor = (0.5, 0.95)
        ncol = 4
        handletextpad = 0.2
        columnspacing = 0.3
        labelspacing = 0.2
        handlelength = 0.8
    else:
        bbox_to_anchor, ncol, handletextpad, columnspacing, labelspacing, handlelength = args
    
    ax.legend(
        handles=handles,
        loc='lower center',
        bbox_to_anchor=bbox_to_anchor,
        ncol=ncol,
        fontsize=10,
        frameon=False,
        handletextpad=handletextpad,
        columnspacing=columnspacing,
        labelspacing=labelspacing,
        handlelength=handlelength
    )

# Simulation parameters
NUM_TYPES = [50, 100, 250, 500]
NUM_TYPES_REDUCED = [50, 250]
METRICS = ['shannon', 'pr', 'r50']
METRIC_LABELS = [r'$S/\ln(N)$', r'$PR/N$', r'$R_{50}/N/2$']
CHANGE_LABELS = [r'$\Delta S/\ln{N}$', r'$\Delta PR/N$', r'$\Delta R_{50}/N/2$']
DIST = 'dirichlet'
DISTS = ['dirichlet', 'uniform', 'beta']
SIGN = 'nonzero'
FREE = 'freevar'
LOOPS = 1000

# Plot parameters
PT = 1./72.27 
PRWIDTH = 246.*PT
COLORS = ['royalblue', 'goldenrod', 'deeppink', 'teal']
COLORS_REDUCED = ['royalblue', 'deeppink']
DARK_COLORS = ['darkblue', 'darkgoldenrod', 'mediumvioletred', 'darkslategray']
NUM_MARKERS = ['o', 'D', '>', 's']
NUM_MARKERS_REDUCED = ['o', '>']
NUM_HANDLES = [
    Line2D([0], [0], marker=NUM_MARKERS[0], linestyle='None', markersize=4, color=COLORS[0]), 
    Line2D([0], [0], marker=NUM_MARKERS[1], linestyle='None', markersize=4, color=COLORS[1]),
    Line2D([0], [0], marker=NUM_MARKERS[2], linestyle='None', markersize=4, color=COLORS[2]),
    Line2D([0], [0], marker=NUM_MARKERS[3], linestyle='None', markersize=4, color=COLORS[3]),
]
SPEED_HANDLES = [
    Line2D([0], [0], color='blue', lw=2, linestyle='--', label=r'$v_s$'),
    Line2D([0], [0], color='orange', lw=2, linestyle='-', label=r'$v_\mu$'),
]
SUPP_HANDLES = [
    Line2D([0], [0], marker=NUM_MARKERS_REDUCED[0], linestyle='None', markersize=4, color=COLORS_REDUCED[0]), 
    Line2D([0], [0], marker=NUM_MARKERS_REDUCED[0], linestyle='None', markersize=4, markerfacecolor='none', color=COLORS_REDUCED[0]),
    Line2D([0], [0], marker=NUM_MARKERS_REDUCED[1], linestyle='None', markersize=4, color=COLORS_REDUCED[1]),
    Line2D([0], [0], marker=NUM_MARKERS_REDUCED[1], linestyle='None', markersize=4, markerfacecolor='none', color=COLORS_REDUCED[1]),
]
SUPP_COVCORR_HANDLES = [
    Line2D([0], [0], marker=NUM_MARKERS_REDUCED[0], linestyle='None', markersize=4, markerfacecolor='none', color='black', label=rf'$N={NUM_TYPES_REDUCED[0]}$'),
    Line2D([0], [0], marker=NUM_MARKERS_REDUCED[1], linestyle='None', markersize=4, markerfacecolor='none', color='black', label=rf'$N={NUM_TYPES_REDUCED[1]}$'),
]