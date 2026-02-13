"""Generate figure showing absolute and relative errors of equilibrium log relation."""

import plotparams as params

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

args = params.parse_arguments('logerrors.pdf', 'logerrors', 'Plot log relation errors')

def plot_errorbar(ax, x, y, yerr, marker,color):
    """Plot error bar."""
    ax.errorbar(
        x, y,
        yerr=yerr,
        fmt=marker,
        markersize=3.5,
        capsize=3,
        elinewidth=1,
        color=color,
        ecolor=color
        )

def plot_errors(ax, log_errors):
    """Plot errors across different N."""
    for i, log_error in enumerate(log_errors):
        yerr = [np.sqrt(log_error['med']-log_error['cilo']), np.sqrt(log_error['cihi']-log_error['med'])]
        x = log_error['F']
        y = np.sqrt(log_error['med'])
        plot_errorbar(ax, x, y, yerr, params.NUM_MARKERS[i], params.COLORS[i])


# Read simulations
rel_errors = []
abs_errors = []
for num in params.NUM_TYPES:
    logrel = pd.read_pickle(args.simdir + f'/logrel_error_N{num}_L{params.LOOPS}_{params.DIST}_{params.SIGN}_{params.FREE}.pkl')
    logabs = pd.read_pickle(args.simdir + f'/logabs_error_N{num}_L{params.LOOPS}_{params.DIST}_{params.SIGN}_{params.FREE}.pkl')
    
    rel_errors.append(logrel)
    abs_errors.append(logabs)

# Create figure
params.use_tex()
fig, axes = plt.subplots(
    nrows=2,
    ncols=1,
    sharey='row',
    figsize=(params.PRWIDTH, params.PRWIDTH*1.15),
    gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.2}
)

# Set parameters of plot
for handle, num in zip(params.NUM_HANDLES, params.NUM_TYPES):
    handle.set_label(rf'$N={num}$')
params.create_legends(axes[0], params.NUM_HANDLES)
for i in range(4):
    axes[0].axvline(10**(i+4), color=params.DARK_COLORS[i], linestyle='dotted')
    axes[0].annotate('', xy=(10**(i+4), 0.108), xytext=(2*10**(i+3), 0.108), arrowprops=dict(arrowstyle='-|>', lw=2, color=params.DARK_COLORS[i]))
axes[0].set_ylabel(r'Relative error $e_{rel}$', fontsize=10)
axes[1].set_ylabel(r'Absolute error $e_{abs}$', fontsize=10)
axes[1].set_xlabel(r"$F$")
for ax in axes.flatten():
    ax.tick_params(labelsize=8)
    ax.set_xscale('log')

# Plot errors
plot_errors(axes[0], rel_errors)
plot_errors(axes[1], abs_errors)

# Save
plt.savefig(args.filename, dpi=300, bbox_inches="tight")
