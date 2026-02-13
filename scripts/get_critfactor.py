"""Get change in degree of localization from a quasilocalized state across multiple realizations of F."""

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
parser.add_argument("-m", "--metric", default="r50", help="Measure of degree of localization")
parser.add_argument("-as", "--astart", type=float, default=1e-1, help="Smallest alpha")
parser.add_argument("-ae", "--aend", type=float, default=1e1, help="Largest alpha")
parser.add_argument("-an", "--anum", type=int, default=20, help="Number of alphas")
parser.add_argument("-l", "--loops", type=int, default=500, help="Number of loops per alpha")
parser.add_argument("-n", "--typenum", type=int, default=100, help="Number of types")
parser.add_argument("-d","--dist", default="dirichlet", help="Distribution of mutation rates")
parser.add_argument("-s", "--sign", default="nonzero", help="Sign of the influx rates")
parser.add_argument("-fvar", "--free_variance", action="store_true", help="Adjust variance of influx rates")
parser.add_argument("-dir", "--output_dir", default=".", help="Directory of saved file")
parser.add_argument("-fname", "--filename", default="", help="Filename")
args = parser.parse_args()

# Set variables
num_alphas = args.anum
alphas = np.logspace(np.log10(args.astart), np.log10(args.aend), num_alphas)
loops = args.loops
N = args.typenum
match N:
    case 50:
        F = 1.5e3
    case 100:
        F = 5e3
    case 250:
        F = 3e4
    case 500:
        F = 1e5
    case 1000:
        F = 5e5 
    case _:
        F = N**2
free_variance = args.free_variance

# Create simulation dataframe
columns = ["alpha", "deg1_med", "deg2_med", "mean", "std", "med", "mad", "q1", "q3", "iqr", "cilo", "cihi", "whislo", "whishi", "flier"]
sub_df = pd.DataFrame(columns=columns)
div_df = pd.DataFrame(columns=columns)


def get_population(args):
    """Get degree of localization compared to quasilocalization population."""
    metric, alpha, F, N, sign, dist, free_variance = args 
    retry = True
    while retry:
        qs = QuasiSpecies(F=F,
                        N=N, 
                        sign=sign, 
                        symmetry=False, 
                        dist=dist, 
                        gauge=True, 
                        free_variance=free_variance)
        qs.compute_degrees()
        qs.compute_factors()
        if qs.error == "":
            retry = False
        else:
            print(qs.error)
    
    retry = True
    F2 = qs.H*alpha
    while retry:
        qs2 = QuasiSpecies(F=F2, 
                        N=N, 
                        sign=sign, 
                        symmetry=False, 
                        dist=dist, 
                        gauge=True, 
                        free_variance=free_variance)
        qs2.compute_degrees()
        if qs2.error == "":
            retry = False
        else:
            print(qs2.error)

    match metric:
        case "shannon":
            subtraction = qs2.shannon - qs.shannon
            division = qs2.shannon/qs.shannon
            deg1 = qs.shannon
            deg2 = qs2.shannon
        case "r50":
            subtraction = qs2.R50 - qs.R50
            division = qs2.R50/qs.R50
            deg1 = qs.R50
            deg2 = qs2.R50
        case "pr":
            subtraction = qs2.PR - qs.PR
            division = qs2.PR/qs.PR
            deg1 = qs.PR
            deg2 = qs2.PR
    
    return subtraction, division, deg1, deg2

def get_stats(data, alpha, degrees1, degrees2):
    """Get boxplot statistics."""
    deg1_med = np.median(degrees1)
    deg2_med = np.median(degrees2)
    stats = cbook.boxplot_stats(data)[0]
    mean = stats['mean']
    std = np.std(data, ddof=1)
    median = stats['med']
    mad_value = np.median(np.abs(stats['med']-np.array(data)))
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

    data_summary = [alpha, deg1_med, deg2_med, mean, std, median, mad, q1, q3, iqr, cilo, cihi, whislo, whishi, flier]
    return data_summary


def main():
    nproc = cpu_count() 
    # Getting errors
    with Pool(processes=nproc) as pool:
        for alpha in tqdm(alphas):


            params = [(args.metric, alpha, F, N, args.sign, args.dist, free_variance)] * loops

            results = list(
                tqdm(
                    pool.imap(get_population, params),
                    total=loops,
                    leave=False
                )
            )
            subtractions, divisions, degrees1, degrees2 = map(list, zip(*results))
            sub_df.loc[len(sub_df)] = get_stats(subtractions, alpha, degrees1, degrees2)
            div_df.loc[len(div_df)] = get_stats(divisions, alpha, degrees1, degrees2)

    # Save simulation results
    if free_variance:
        free_str = "freevar"
    else:
        free_str = "freemut"
    if args.filename == "":
        sub_filename = f"crit_sub_{args.metric}_N{N}_L{loops}_{args.dist}_{args.sign}_{free_str}.pkl"
        div_filename = f"crit_div_{args.metric}_N{N}_L{loops}_{args.dist}_{args.sign}_{free_str}.pkl"
    else:
        sub_filename = args.filename + f"_sub_{args.metric}.pkl"
        div_filename = args.filename + f"_div_{args.metric}.pkl"

    sub_path = os.path.join(args.output_dir, sub_filename)
    div_path = os.path.join(args.output_dir, div_filename)
    sub_df.to_pickle(sub_path)
    div_df.to_pickle(div_path)

if __name__ == "__main__":
    main()