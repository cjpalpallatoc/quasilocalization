"""Generate figure showing localization and delocalization speeds over time for different F."""

from quasispecies import QuasiSpecies
import plotparams as params

import matplotlib.pyplot as plt

def get_speeds(F, N, alpha):
    """Get localization and delocalization speeds over time."""
    retry = True
    while retry:
        qs = QuasiSpecies(F=F*alpha,
                        N=N, 
                        sign="nonzero", 
                        symmetry=False, 
                        dist="dirichlet", 
                        gauge=True, 
                        free_variance=True)
        qs.solve()
        if qs.error == "":
            retry = False
    qs.compute_factors()
    qs.compute_speeds(gauge=True)
    qs.compute_degrees()
    loc_speed = qs.vloc_sq
    del_speed = qs.vdel_sq
    time = qs.time/qs.time[-1]
    return time, loc_speed, del_speed

def plot_speeds(ax, num, F, N, alpha):
    """Plot localization and delocalization speeds."""
    for i in range(num):
        t, ls, ds = get_speeds(F, N, alpha)
        ax.plot(t, ds, color='orange')
        ax.plot(t, ls, color='blue', ls='dashed')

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
args = ((0.5, 0.9), 2, 0.5, 0.75, 0.2, 1.75)
params.create_legends(axes[0], params.SPEED_HANDLES, args)
axes[1].set_ylabel('Speeds', fontsize=10)
axes[2].set_xlabel(r'$t/t_{max}$', fontsize=10)

# Plot speeds
alphas = [1e3, 1, 1e-3]
for i, alpha in enumerate(alphas):
    plot_speeds(axes[i], 5, 1.5e3, 50, alpha)
    axes[i].set_yscale('log')
    axes[i].set_xscale('log')
    axes[i].set_xlim(1e-3, 1)
    axes[i].tick_params(labelsize=8)

# Save figure
plt.savefig('speeds.pdf', dpi=300, bbox_inches='tight')