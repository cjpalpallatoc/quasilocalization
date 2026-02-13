"""Generate figure showing degree of localization and frequency time-evolution for different F."""

from quasispecies import QuasiSpecies
import plotparams as params

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def get_dynamics(F, N, sign, dist):
    """Get frequencies over time."""
    retry = True
    while retry:
        qs = QuasiSpecies(F=F,
                        N=N, 
                        sign=sign, 
                        symmetry=False, 
                        dist=dist, 
                        gauge=True, 
                        free_variance=True)
        qs.solve()
        if qs.error == "":
            retry = False
    return qs.time, qs.p

# Read simulations
args = params.parse_arguments('degrees.pdf', 'logerrors', 'Plot of degrees')
rel_errors = []
abs_errors = []
for num in params.NUM_TYPES:
    logrel = pd.read_pickle(args.simdir + f'/logrel_error_N{num}_L{params.LOOPS}_{params.DIST}_{params.SIGN}_{params.FREE}.pkl')
    logabs = pd.read_pickle(args.simdir + f'/logabs_error_N{num}_L{params.LOOPS}_{params.DIST}_{params.SIGN}_{params.FREE}.pkl')
    rel_errors.append(logrel)
    abs_errors.append(logabs)

# Create figure
params.use_tex()
fig = plt.figure(figsize=(params.PRWIDTH, params.PRWIDTH*1.3))
main_grid = fig.add_gridspec(nrows=2, ncols=1, hspace=0.3, height_ratios=[2.25, 1])

# Plot top grid
top_grid = main_grid[0].subgridspec(nrows=3, ncols=1, hspace=0.15)

# Set parameters of top grid
top_axes = []
for i, cell in enumerate(top_grid):
    if i == 0:
        ax = fig.add_subplot(cell)
    else:
        ax = fig.add_subplot(cell, sharex=top_axes[0])

    if i == 2:
        ax.set_xlabel(r'$F$')
    else:
        ax.tick_params(labelbottom=False)
    top_axes.append(ax)

for handle, num in zip(params.NUM_HANDLES, params.NUM_TYPES):
    handle.set_label(rf'$N={num}$')
params.create_legends(top_axes[0], params.NUM_HANDLES)

# Plot degrees of localization
for i, (metric, metric_label) in enumerate(zip(params.METRICS, params.METRIC_LABELS)):
    for j in range(4):
        joined_x = np.hstack([abs_errors[j]['F'], rel_errors[j]['F']]) 
        joined_y =np.hstack([abs_errors[j][metric], rel_errors[j][metric]])
        top_axes[i].scatter(joined_x, joined_y, marker=params.NUM_MARKERS[j], color=params.COLORS[j], s=12)
    top_axes[i].set_ylabel(metric_label, fontsize=10)
    top_axes[i].tick_params(labelsize=8)
    top_axes[i].set_xlim(1e0, 1e8)
top_axes[0].set_xscale('log')

# Plot bottom grid: frequency time-evolution
bottom_grid = main_grid[1].subgridspec(nrows=1, ncols=3, hspace=0.4, wspace=0.1)

# Set parameters of bottom grid
bottom_axes = []
for i, cell in enumerate(bottom_grid):
    if i == 0:
        ax = fig.add_subplot(cell)
        ax.set_ylabel(r'Frequency $\ln(p_i)$', fontsize=10)
    else:
        ax = fig.add_subplot(cell, sharey=bottom_axes[0])

    if i == 1:
        ax.set_xlabel(r'$t/t_{max}$', fontsize=10)
    if i != 0:
        ax.tick_params(labelleft=False)
    bottom_axes.append(ax)

# Plot time-evolution of frequencies
factors = [1, 1.5e3, 5.5e5]
N = 50
for i, F in enumerate(factors):
    x, y = get_dynamics(F, N, 'nonzero', 'dirichlet')
    bottom_axes[i].plot(x/x[-1], np.log(y), color='teal', alpha=0.5)
    bottom_axes[i].tick_params(labelsize=8)

# Save figure
plt.savefig(args.filename, dpi=300, bbox_inches='tight')