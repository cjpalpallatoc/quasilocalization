"""Get errors of localization and delocalization speed approximations."""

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
if error_type == 'div':
    df = pd.DataFrame(columns=columns)
else:
    loc_df = pd.DataFrame(columns=columns)
    del_df = pd.DataFrame(columns=columns)

def get_errors(args):
    """Get error of localization and delocalization speed approximations."""
    error_type, F, N, sign, dist, free_variance = args 
    qs = QuasiSpecies(F=F, 
                        N=N, 
                        sign=sign, 
                        symmetry=False, 
                        dist=dist, 
                        gauge=True, 
                        free_variance=free_variance)
    qs.compute_eq_speeds()
    qs.compute_degrees()

    error = None
    loc_error = None
    del_error = None
    if error_type == 'rel':
        loc_error = qs.ave_vloc_sq_eq/qs.vloc_sq_eq - 1
        del_error = qs.ave_vdel_sq_eq/qs.vdel_sq_eq - 1
    elif error_type == 'abs':
        loc_error = qs.ave_vloc_sq_eq - qs.vloc_sq_eq
        del_error = qs.ave_vdel_sq_eq - qs.vdel_sq_eq
    elif error_type == 'div':
        error = (qs.ave_vdel_sq_eq - qs.vdel_sq_eq)/(qs.ave_vloc_sq_eq - qs.vloc_sq_eq) - 1

    return qs.shannon_norm, qs.PR_norm, qs.R50_norm, (qs.F_emp/qs.F - 1)**2, loc_error, del_error, error

def get_stats(F, factor_errors, shannons, PRs, R50s, errors):
    """Get boxplot statistics."""
    factor_error = np.median(factor_errors)
    shannon = np.median(shannons)
    pr = np.median(PRs)
    r50 = np.median(R50s)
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

    errors_summary = [F, factor_error, shannon, pr, r50, mean, std, median, mad, q1, q3, iqr, cilo, cihi, whislo, whishi, flier]
    return errors_summary

def main():
    nproc = cpu_count() 
    with Pool(processes=nproc) as pool:
        for F in tqdm(factors):

            params = [(error_type, F, N, args.sign, args.dist, free_variance)] * loops

            results = list(
                tqdm(
                    pool.imap(get_errors, params),
                    total=loops,
                    leave=False
                )
            )
            shannons, PRs, R50s, factor_errors, loc_errors, del_errors, errors = map(list, zip(*results))

            # Get boxplot statistics 
            if error_type == 'div':
                df.loc[len(df)] = get_stats(F, factor_errors, shannons, PRs, R50s, errors)
            else:
                loc_df.loc[len(loc_df)] = get_stats(F, factor_errors, shannons, PRs, R50s, loc_errors)
                del_df.loc[len(del_df)] = get_stats(F, factor_errors, shannons, PRs, R50s, del_errors)
    
    # Save simulation results
    if free_variance:
        free_str = "freevar"
    else:
        free_str = "freemut"
    if args.filename == "":
        if error_type == 'div':
            filename = f"covdiv_relerr_N{N}_L{loops}_{args.dist}_{args.sign}_{free_str}.pkl"
        else:
            loc_filename = f"covloc_{error_type}err_N{N}_L{loops}_{args.dist}_{args.sign}_{free_str}.pkl"
            del_filename = f"covdel_{error_type}err_N{N}_L{loops}_{args.dist}_{args.sign}_{free_str}.pkl"
    else:
        if error_type == 'div':
            filename = args.filename + f"_covdiv_relerr.pkl"
        else:
            loc_filename = args.filename + f"_covloc_{error_type}err.pkl"
            del_filename = args.filename + f"_covdel_{error_type}err.pkl"

    if error_type == 'div':
        path = os.path.join(args.output_dir, filename)
        df.to_pickle(path)
    else:
        loc_path = os.path.join(args.output_dir, loc_filename)
        del_path = os.path.join(args.output_dir, del_filename)
        loc_df.to_pickle(loc_path)
        del_df.to_pickle(del_path)

if __name__ == "__main__":
    main()