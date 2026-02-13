import plotparams as params

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

args = params.parse_arguments('supp_covcorrections.pdf', 'covcorrections', 'Plot supplementary covariance corrections', supp=True)


def read_files(simdir, speed, dist, sign, mode, error_type='abs'):
    corrections = []
    for num in params.NUM_TYPES_REDUCED:
        correction = pd.read_pickle(simdir + '/' + f'cov{speed}_{error_type}err_N{num}_L1000_{dist}_{sign}_{mode}.pkl')
        corrections.append(correction)
    return corrections

def plot_errorbar(ax, x, y, yerr, marker, color, filled):
    """Plot error bar."""
    if filled:
        mfc='auto'
        alpha=0.8
    else:
        mfc='None'
        alpha=1
    ax.errorbar(
        x, y,
        yerr=yerr,
        fmt=marker,
        markersize=3.5,
        markerfacecolor=mfc,
        capsize=3,
        elinewidth=1,
        color=color,
        ecolor=color,
        alpha=alpha
        )


def plot_corrections(ax, covcorrections, speed, filled=False):
    """Plot errors across different N."""
    if speed == 'loc':
        color = 'blue'
    elif speed == 'del':
        color = 'orange'
    else:
        color = 'teal'
    for i, covcorr in enumerate(covcorrections):
        yerr = [np.arcsinh(covcorr['med']-covcorr['q1']), np.arcsinh(covcorr['q3']-covcorr['med'])]
        x = covcorr['F']
        y = np.arcsinh(-covcorr['med'])
        # The outer negative sign in y is there because the corrections computed are E[v_x] - v_x
        # We want to plot v_x - E[v_x] =: C_x(p)
        plot_errorbar(ax, x, y, yerr, params.NUM_MARKERS_REDUCED[i], color, filled)

# Create figure for covariance corrections
params.use_tex()
fig, axes = plt.subplots(
    nrows=2,
    ncols=3,
    sharey='row',
    sharex='col',
    figsize=(params.PRWIDTH*2, params.PRWIDTH*1.15),
    gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.1, 'wspace': 0.1}
)
legend_args = ((1.7, 0.97), 2, 0.2, 1.5, 0.2, 0.8)
params.create_legends(axes[0, 0], params.SUPP_COVCORR_HANDLES, args=legend_args)

# Plot covariance corrections to E[v_s] and E[v_u]
speeds = ['loc', 'del', 'div']
for i, dist in enumerate(params.DISTS):
    for j, speed in enumerate(speeds[:-1]):
        corrections = read_files(args.simdir, speed, dist, 'nonzero', 'freevar', 'abs')
        plot_corrections(axes[j,i], corrections, speed)
        axes[j,i].set_xscale('log')
        axes[j,i].tick_params(labelsize=8)

axes[0,0].set_ylabel(r'$\sinh^{-1}[\mathcal{C}_s(\textbf{p}^*)]$', fontsize=10)
axes[1,0].set_ylabel(r'$\sinh^{-1}[\mathcal{C}_\mu(\textbf{p}^*)]$', fontsize=10)
fig.supxlabel(r'Localization factor $F$', fontsize=10)


# Save figure
plt.savefig('supp_covcorrections.pdf', dpi=300, bbox_inches='tight')


# Create figure for relative size of covariance corrections compared to each other
fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    sharey='row',
    figsize=(params.PRWIDTH*2, params.PRWIDTH*0.575),
    gridspec_kw={'wspace': 0.1}
)
params.create_legends(axes[0], params.SUPP_COVCORR_HANDLES, args=legend_args)

for i, dist in enumerate(params.DISTS):
    corrections = read_files(args.simdir, speeds[2], dist, 'nonzero', 'freevar', 'rel')
    plot_corrections(axes[i], corrections, speeds[2])
    axes[i].set_xscale('log')
    axes[i].tick_params(labelsize=8)
    axes[i].axhline(np.arcsinh(1), color='black', linestyle='dashed') # C_s is 100% greater than C_u
    axes[i].axhline(np.arcsinh(-1), color='black', linestyle='dashed') # C_u is 100% greater than C_s

axes[0].set_ylabel(r'$\sinh^{-1}[1- \mathcal{C}_\mu(\textbf{p}^*)/\mathcal{C}_s(\textbf{p}^*)]$', fontsize=10)
axes[1].set_xlabel(r'Localization factor $F$', fontsize=10)

# Save figure
plt.savefig('supp_covcorr_relsize.pdf', dpi=300, bbox_inches='tight')