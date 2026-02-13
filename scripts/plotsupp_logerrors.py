import plotparams as params

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


args = params.parse_arguments('supp_logerrors.pdf', 'logerrors', 'Plot supplementary log relation errors', supp=True)

def read_files(error_type, dist, sign, free, simdir=None):
    if free:
        mode = 'freevar'
    else:
        mode = 'freemut'
    if simdir is None:
        simdir = args.simdir
    else:
        simdir = simdir
    errors = []
    for num in params.NUM_TYPES_REDUCED:
        logerror = pd.read_pickle(simdir + f'/log{error_type}_error_N{num}_L1000_{dist}_{sign}_{mode}.pkl')
        errors.append(logerror)
    return errors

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

def plot_errors(ax, log_errors, filled):
    """Plot errors across different N."""
    for i, log_error in enumerate(log_errors):
        yerr = [np.sqrt(log_error['med']-log_error['cilo']), np.sqrt(log_error['cihi']-log_error['med'])]
        x = log_error['F']
        y = np.sqrt(log_error['med'])
        plot_errorbar(ax, x, y, yerr, params.NUM_MARKERS_REDUCED[i], params.COLORS_REDUCED[i], filled)

def read_file(simdir, err, num, loops, dist, sign, free):
    """Read simulation result."""
    sim = pd.read_pickle(simdir + f'/log{err}_error_N{num}_L{loops}_{dist}_{sign}_{free}.pkl')
    return sim

def save_figure(sign):
    # Create figure
    fig, axes = plt.subplots(
        nrows=2,
        ncols=3,
        sharey='row',
        figsize=(params.PRWIDTH*2, params.PRWIDTH*1.15),
        gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.2, 'wspace': 0.1}
    )

    handle_labels = [r'$N=50$ (free $\mathbb{V}[s]$, fixed $\mathbb{E}[\mu]$)',
                     r'$N=50$ (fixed $\mathbb{V}[s]$, free $\mathbb{E}[\mu]$)',
                     r'$N=250$ (free $\mathbb{V}[s]$, fixed $\mathbb{E}[\mu]$)', 
                     r'$N=250$ (fixed $\mathbb{V}[s]$, free $\mathbb{E}[\mu]$)']
    for i, handle in enumerate(params.SUPP_HANDLES):
        handle.set_label(handle_labels[i])
    axes[0,0].legend(
        handles=params.SUPP_HANDLES,
        loc='lower center',
        bbox_to_anchor=(1.7, 1),
        ncol=2,
        fontsize=10,
        frameon=False,
        handletextpad=0.2,
        columnspacing=0.3,
        labelspacing=0.2,
        handlelength=0.8
    )

    # Plot errors
    error_types = ['rel', 'abs']
    error_label = [r'Relative error $e_{rel}$', r'Absolute error $e_{abs}$']
    free_variance = [True, False]
    dists = ['dirichlet', 'uniform', 'beta']
    for i, dist in enumerate(dists): 
        for j, error_type in enumerate(error_types): # Going over each column first
            ax = axes[j,i]
            if i == 0:
                labelleft = True
                ax.set_ylabel(error_label[j])
            else:
                labelleft = False
            ax.set_xscale('log')
            ax.tick_params(labelsize=8, labelleft=labelleft)
            for free in free_variance:
                if dist == 'dirichlet':
                    simdir = '../simulations/logerrors'
                else:
                    simdir = None
                errors = read_files(error_type, dist, sign, free, simdir)
                plot_errors(ax, errors, filled=free)
    
    fig.supxlabel(r'Localization factor $F$', fontsize=10)

    plt.savefig(f'supp_logerrors_{sign}.pdf', dpi=300, bbox_inches='tight')

params.use_tex()
save_figure('nonzero')
save_figure('positive')