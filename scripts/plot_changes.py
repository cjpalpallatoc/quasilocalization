"""Generate figure for change in degree of localization for different s_max/u_max."""

import plotparams as params

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_sub_errorbar(ax, df, norm, marker, color):
    """Plot errorbar."""
    x = df['alpha']
    y = df['med']/norm
    yerr = [np.array(df['med']-df['q1'])/norm, np.array(df['q3']-df['med'])/norm]
    ax.errorbar(
        x, y,
        yerr=yerr,
        fmt=marker,
        markersize=3.5,
        markerfacecolor='none',
        capsize=3,
        elinewidth=1,
        color=color,
        ecolor=color
        )

def read_sub_error(degree):
    """Read simulations."""
    critratio_subs = []
    for num in params.NUM_TYPES:
        sub = pd.read_pickle(args.simdir + '/' + f"critratio_sub_{degree}_N{num}_L{params.LOOPS}_{params.DIST}_{params.SIGN}_{params.FREE}.pkl")
        critratio_subs.append(sub)
    return critratio_subs

# Create figure
params.use_tex()
fig, axes = plt.subplots(
    nrows=3,
    ncols=1,
    sharex=True,
    figsize=(params.PRWIDTH, params.PRWIDTH*1.1),
    gridspec_kw={'hspace': 0.15}
)

# Set parameters of plot
for handle, num in zip(params.NUM_HANDLES, params.NUM_TYPES):
    handle.set_label(rf'$N={num}$')
    handle.set_mfc('none')
params.create_legends(axes[0], params.NUM_HANDLES)
axes[2].set_xlabel(r'$s_{max}/N\mu_{max}$', fontsize=10)

# Read simulations and plot change in degree of localization
args = params.parse_arguments('degree_changes.pdf', 'critratio', 'Plot of degree changes')
for i, ylabel in enumerate(params.CHANGE_LABELS):
    crit_subs = read_sub_error(params.METRICS[i])
    for j, crit in enumerate(crit_subs):
        if params.METRICS[i] == 'shannon':
            norm = np.log(params.NUM_TYPES[j])
        elif params.METRICS[i] == 'r50':
            norm = params.NUM_TYPES[j]/2
        else:
            norm = params.NUM_TYPES[j]
        plot_sub_errorbar(axes[i], crit, norm, marker=params.NUM_MARKERS[j], color=params.COLORS[j])
    axes[i].axvline(1, color='black', lw=1, ls='dashed')
    axes[i].axhline(0, color='black', lw=1, ls='dashed')
    axes[i].set_xscale('log')
    axes[i].set_ylabel(ylabel, fontsize=10)
    axes[i].tick_params(labelsize=8)
    
# Save figure
plt.savefig('changes.pdf', dpi=300, bbox_inches='tight')