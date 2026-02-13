from quasispecies import QuasiSpecies
import plotparams as params

import matplotlib.pyplot as plt
import numpy as np

def get_rates(F, N, sign, dist):
    """Get influx and mutation rates."""
    qs = QuasiSpecies(F=F,
                    N=N, 
                    sign=sign, 
                    symmetry=False, 
                    dist=dist, 
                    gauge=True, 
                    free_variance=True)
    mask = ~np.eye(qs.u.shape[0], dtype=bool)
    flat_u = qs.u[mask].flatten()
    print(f'Dist: {dist}, Empirical F: {np.round(qs.F_emp, 3)}, V[s]: {np.round(qs.var_s, 3)}, E[u]^2: {np.round(qs.mean_u_sq, 3)}')
    return [qs.s, flat_u]

# Create figure
params.use_tex()
fig, axes = plt.subplots(
    nrows=2,
    ncols=3,
    sharey='row',
    figsize=(params.PRWIDTH*2, params.PRWIDTH*1.15),
    gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.35, 'wspace': 0.1}
)

# Plot rate distributions
F = 1e3
N = 100
xlabels = [r'Influx rate $s_i$', r'Mutation rate $\mu_i$']
sign = 'nonzero'
for i, dist in enumerate(params.DISTS):
    rates = get_rates(F, N, sign, dist)
    for j in range(2):
        axes[j,i].hist(rates[j], bins=40, color='teal')
        axes[j,i].tick_params(labelsize=8)
        if i == 1:
            axes[j,i].set_xlabel(xlabels[j], fontsize=10)
fig.supylabel('Count', fontsize=10, x=0.06)

# Save figure
plt.savefig('supp_distributions.pdf', dpi=300, bbox_inches='tight')




