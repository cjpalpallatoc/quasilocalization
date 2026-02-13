"""Generate figure showing time-evolution of v_s/v_u."""

from quasispecies import QuasiSpecies
import plotparams as params

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

F = 5e3
ratios = np.logspace(-2,2,150)

def get_dominance(args):
    """Get v_s/v_u over time."""
    R, N, sign, dist = args
    retry = True
    while retry:
        qs = QuasiSpecies(R=R,
                        N=N, 
                        sign=sign, 
                        symmetry=False, 
                        dist=dist, 
                        gauge=True, 
                        free_variance=True)
        qs.solve()
        if qs.error == "":
            retry = False
    qs.compute_factors()
    qs.compute_speeds(gauge=True)
    qs.compute_degrees()
    dom = qs.vloc_sq/qs.vdel_sq
    normalized_time = qs.time/qs.time[-1]
    return dom, normalized_time

def plot(dominances, times):
    
    params.use_tex()
    # Create figure
    plt.figure(figsize=(params.PRWIDTH, params.PRWIDTH*0.8))

    # Set paremeters of plot
    plt.yscale('log')
    plt.xscale('log')
    plt.ylabel(r'$v_s/v_\mu$', fontsize=10)
    plt.xlabel(r'$s_{max}/N\mu_{max}$', fontsize=10)
    plt.xticks(fontsize=8)
    plt.yticks([1e-4, 1e-2, 1e0, 1e2, 1e4], fontsize=8)
    plt.axvline(x=1, color='black', lw=1, ls='dashed')
    viridis_cmap = plt.cm.viridis
    colors = viridis_cmap(np.linspace(0,1,len(times[0])))

    # Plot v_s/v_u over time
    for i in range(len(times[0])):
        p_t = []
        for j in range(len(ratios)):
            p_t.append(dominances[j][i])
        plt.plot(ratios,  p_t, color=colors[i], lw=0.2)

    # Create colorbar legend
    ax = plt.gca()
    fig = plt.gcf()
    bbox = ax.get_position()
    cax = fig.add_axes([
        bbox.x0 + 0.58 * bbox.width, bbox.y0 + 0.3 * bbox.height,
        0.35  * bbox.width, 0.04 * bbox.height
    ])
    norm = mpl.colors.LogNorm(vmin=1, vmax=1000)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=viridis_cmap)
    sm.set_array([])
    cbar = plt.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Time step", fontsize=8)
    cbar.set_ticks([1, 10, 100, 1000])
    cbar.ax.tick_params(labelsize=8)

    # Save fig
    plt.savefig('ratios.pdf', dpi=300, bbox_inches='tight')

def main():
    nproc = cpu_count() 
    with Pool(processes=nproc) as pool:
        dom_params = [(R, 100, 'nonzero', 'dirichlet') for R in ratios]
        results = list(
            tqdm(
                pool.imap(get_dominance, dom_params),
                total=len(ratios),
                leave=False
            )
        )
        dominances, times = map(list, zip(*results))

    plot(dominances, times)

if __name__ == "__main__":
    main()