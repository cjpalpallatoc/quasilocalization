"""Get errors of equilibrium log relation for multiple parameter realizations."""

from quasispecies import QuasiSpecies

import argparse
import numpy as np
from tqdm import tqdm
import pandas as pd
import os
from matplotlib import cbook
from multiprocessing import Pool, cpu_count

# Read input
parser = argparse.ArgumentParser(description="Error computation of log relation")
parser.add_argument("-e", "--error", required=True, help="Type of error to calculate")
parser.add_argument("-fs", "--fstart", type=float, default=11, help="Smallest factor")
parser.add_argument("-fe", "--fend", type=float, default=1e11, help="Largest factor")
parser.add_argument("-fn", "--fnum", type=int, default=20, help="Number of factors")
parser.add_argument("-l", "--loops", type=int, default=500, help="Number of loops per factor")
parser.add_argument("-n", "--typenum", type=int, default=100, help="Number of types")
parser.add_argument("-d","--dist", default="dirichlet", help="Distribution of mutation rates")
parser.add_argument("-s", "--sign", default="nonzero", help="Sign of the influx rates")
parser.add_argument("-fvar", "--free_variance", action="store_true", help="Adjust variance of influx rates")
parser.add_argument("-dir", "--output_dir", default=".", help="Directory of saved file")
parser.add_argument("-fname", "--filename", default="", help="Filename")
args = parser.parse_args()

# Set variables
num_factors = args.fnum
factors = np.logspace(np.log10(args.fstart), np.log10(args.fend), num_factors)
loops = args.loops
N = args.typenum
free_variance = args.free_variance
error_type = args.error

# Create simulation dataframe
columns = ["F", "F_error", "shannon", "r50", "pr", "mean", "std", "med", "mad", "q1", "q3", "iqr", "cilo", "cihi", "whislo", "whishi", "fliers"]
df = pd.DataFrame(columns=columns)

def get_logerrors(args):
    """Get error of log relation."""
    error_type, F, N, sign, dist, free_variance = args 
    retry = True
    while retry:
        qs = QuasiSpecies(F=F,
                        N=N,
                        sign=sign,
                        symmetry=False,
                        dist=dist,
                        gauge=True,
                        free_variance=free_variance)
        qs.compute_factors()
        qs.compute_degrees()
        if qs.error == "":
            retry = False

    if error_type == 'logrel':
        error = (np.log10(qs.H)/np.log10(qs.F_emp) - 1)**2
    elif error_type == 'logabs':
        error = (np.log10(qs.H) - np.log10(qs.F_emp))**2
    elif error_type == 'rawrel':
        error = (qs.H/qs.F_emp - 1)**2
    elif error_type == 'rawabs':
        error = (qs.H - qs.F_emp)**2

    return qs.shannon_norm, qs.PR_norm, qs.R50_norm, (qs.F_emp/qs.F - 1)**2, error

def main():
    nproc = cpu_count() 
    with Pool(processes=nproc) as pool:
        for F in tqdm(factors):

            params = [(error_type, F, N, args.sign, args.dist, free_variance)] * loops

            results = list(
                tqdm(
                    pool.imap(get_logerrors, params),
                    total=loops,
                    leave=False
                )
            )
            shannons, PRs, R50s, factor_errors, errors = map(list, zip(*results))

            # Get boxplot statistics 
            factor_error = np.median(factor_errors)
            shannon = np.median(shannons)
            r50 = np.median(R50s)
            pr = np.median(PRs)
            stats = cbook.boxplot_stats(errors)[0]
            mean = stats['mean']
            std = np.std(errors, ddof=1)
            median = stats['med']
            mad_value = np.median(np.abs(stats['med']-np.array(errors)))
            mad = mad_value
            q1 = stats['q1']
            q3 = stats['q3']
            iqr = stats['iqr']
            cilo = stats['cilo']
            cihi = stats['cihi']
            whislo = stats['whislo']
            whishi = stats['whishi']
            if len(stats['fliers']) > 0:
                flier = [np.min(stats['fliers']), np.max(stats['fliers'])]
                if flier[0] == flier[1]:
                    flier.pop()
            else:
                flier = [] 

            data_summary = [F, factor_error, shannon, r50, pr, mean, std, median, mad, q1, q3, iqr, cilo, cihi, whislo, whishi, flier]
            
            df.loc[len(df)] =data_summary
    
    # Save simulation results
    if free_variance:
        free_str = "freevar"
    else:
        free_str = "freemut"
    if args.filename == "":
        filename = f"{error_type}_error_N{N}_L{loops}_{args.dist}_{args.sign}_{free_str}.pkl"
    else:
        filename = args.filename
    path = os.path.join(args.output_dir, filename)
    df.to_pickle(path)

if __name__ == "__main__":
    main()