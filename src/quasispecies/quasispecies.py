"""Main module for generating solution and speeds."""

from . import adjust_variance
from . import adjust_mutation
from . import adjust_ratio
from . import moments

import numpy as np
import warnings
from scipy.linalg import expm
import time as python_time
import copy

class QuasiSpecies():

    def __init__(self,
                 W=None,
                 N=50,
                 F=100,
                 R=None,
                 sign="nonzero",
                 symmetry=False,
                 dist="dirichlet",
                 gauge=True,
                 free_variance=True,
                 ):
        """Set up system parameters.

        Parameters
        ----------
        W : _type_, optional
            The growth matrix, by default None
        N : int, optional
            The number of types, by default 50
        F : int, optional
            The localization factor, by default 100
        R : float, optional
            The value of the ratio s_max/Nu_max, by default None
        sign : str, optional
            The sign of the influx rates, by default "nonzero"
        symmetry : bool, optional
            The symmetry of the growth matrix, by default False
        dist : str, optional
            The distribution of mutation rates, by default "dirichlet"
        gauge : bool, optional
            Whether to use the influx gauge or not, by default True
        free_variance : bool, optional
            Whether to vary the influx rate variance to achieve desired localization factor, by default True
        """

        
        self.error = ""

        if W is None: # Generate growth matrix
            self.N = N
            self.F = F
            self.R = R
            self.symmetry = symmetry
            self.sign = sign
            self.dist = dist
            self.gauge = gauge
            self.free_variance = free_variance
            self.generate_matrix()
            self.F_emp = self.var_s/self.mean_u_sq
            self.F_accuracy = self.F/self.F_emp - 1
        else: # Read input growth matrix
            self.W = W
            self.read_matrix()

        self.get_linear_algebra()

    def get_linear_algebra(self):
        """Get eigenvalues and eigenvectors."""

        # Compute eigenvalues and eigenvectors
        self.l, self.q = np.linalg.eig(self.W)

        # This yields the eigenvalue and *right* (by default) eigenvector of W
        # The right eigenvector q_r is a column vector satisfying Wq_r = λq_r
        # The column eigenvector self.q[:,i] corresponds to the eigenvalue self.l[i]
        self.lmax = np.max(self.l.real)
        self.qmax = self.q[:, np.argmax(self.l.real)].real.flatten()
        self.p_eq = self.qmax/np.sum(self.qmax)

    def generate_matrix(self):
        """Generate the growth matrix."""
        
        if self.R is not None:
            self.s, self.u, self.error = adjust_ratio.generate_rates(self.N, self.R, self.sign)
            self.var_s = np.var(self.s, ddof=1)
            off_diag_mask = ~np.eye(self.u.shape[0], dtype=bool)
            off_diag = self.u[off_diag_mask]
            self.mean_u_sq = (off_diag.mean())**2
            self.var_u = off_diag.var(ddof=1)

            self.F = self.var_s/self.mean_u_sq
        elif self.free_variance:
            # Get mutation rates
            self.u = adjust_variance.generate_mutation_rates(self.N, self.symmetry, self.dist, self.gauge)
            off_diag_mask = ~np.eye(self.u.shape[0], dtype=bool)
            off_diag = self.u[off_diag_mask]
            self.mean_u_sq = (off_diag.mean())**2
            self.var_u = off_diag.var(ddof=1)

            # Get influx rates
            self.s, self.error = adjust_variance.generate_influx_rates(self.N, self.F, self.mean_u_sq, np.min(np.diag(self.u)), self.sign)
            self.var_s = np.var(self.s, ddof=1)
        else:
            # Get influx rates
            self.s, self.error = adjust_mutation.generate_influx_rates(self.N, self.sign)
            self.var_s = np.var(self.s, ddof=1)

            # Get mutation rates
            self.u = adjust_mutation.generate_mutation_rates(self.N, self.F, self.var_s, self.symmetry, self.dist, self.gauge)
            off_diag_mask = ~np.eye(self.u.shape[0], dtype=bool)
            off_diag = self.u[off_diag_mask]
            self.mean_u_sq = (off_diag.mean())**2
            self.var_u = off_diag.var(ddof=1)

        # Compile growth matrix
        self.W = np.zeros((self.N, self.N))
        np.fill_diagonal(self.W, self.s)
        self.W = self.W + self.u
        self.W_diag = np.diag(self.W)
        self.var_W_diag = np.diag(self.W).var(ddof=1)        

    def read_matrix(self):
        """Read input growth matrix and retrieve parameters."""

        # Get mutation and influx rates
        self.s = np.diag(self.W)
        self.var_s = np.var(self.s, ddof=1)
        self.u = self.W.copy()  
        np.fill_diagonal(self.u, 0)

        # Get parameters
        self.N = len(self.W)
        self.mean_u_sq = (np.sum(self.u)/(self.N**2-self.N))**2
        self.F = np.var(self.s, ddof=1)/self.mean_u_sq

    def solve(self,
              time=None,
              t_i=1e-5, 
              t_f=None,
              fold=100,
              init=None):
        """Obtain numerical solution.

        Parameters
        ----------
        time : arr, optional
            The , by default None
        t_i : float, optional
            The initial time point, by default 1e-5
        t_f : float, optional
            The final time of integration, by default None
        fold : float, optional
            The approximate number of times by which the dominant mode is greater than the second-largest mode, by default 100
        init : arr, optional
            The initial values of the absolute frequencies, by default None
        """

        # Get initial condition
        if init is None:
            self.init = np.random.uniform(1, 100, self.N)
        else:
            self.init = np.array(init)

        start = python_time.time()
        repeat = True
        mat = self.W
        while repeat:

            # Get integration time
            if time is None:
                if t_f is None:
                    sorted_l = sorted(self.l.real)
                    t_f = np.log(fold)/(sorted_l[-1] - sorted_l[-2])
                self.time = np.logspace(np.log10(t_i), np.log10(t_f), 1000)#np.linspace(t_i, t_f, 1000)
            else:
                self.time = time

            # Compute exponential matrix
            repeat = self.compute_exponential_matrix(mat)
            if repeat:
                self.error = "Overflow warning."
                return None
                #raise ValueError("Overflow warning.")
                # Rescaling W
                # norm_W = np.linalg.norm(self.W, ord=np.inf)
                # self.W_rescaled = self.W.copy() / norm_W
                # t_f = 1e2
                # time = None
                # mat = self.W_rescaled

            # Give up if too long
            elapsed_time = python_time.time()-start
            if elapsed_time > 5:
                self.error = "Maximum time limit reached before removing RuntimeWarning error."
                return None
                #raise ValueError("Maximum time limit reached before removing RuntimeWarning error.")
        
    def compute_exponential_matrix(self, mat):
        """Obtain time-evolution of frequencies."""

        # Get absolute (n) and relative (p) solutions
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                self.n = np.array([expm(mat*t) @ self.init.T for t in self.time])
                self.p = np.array([n_t /  np.sum(n_t) for n_t in self.n])
                return False
        except RuntimeWarning as e:
            return True
        except Exception as e: 
            self.error = f"A non-runtime error {e} occured."
            return True
            #raise ValueError(f"A non-runtime error {e} occured.")

    def compute_speeds(self, gauge=False):
        """Compute exact and approximate localization & delocalization speeds."""

        if gauge:
            speed_diag = self.s
            speed_var = self.var_s
            self.off_diag = self.u
        else:
            speed_diag = self.W_diag
            speed_var = self.var_W_diag
            self.off_diag = copy.deepcopy(self.u)
            np.fill_diagonal(self.off_diag, np.zeros(self.N))
        
        # Compute exact speeds
        self.vloc_sq = moments.variance(np.tile(speed_diag, (len(self.time), 1)), self.p)
        self.mut_support = np.zeros((len(self.time), self.N))
        self.ave_mut_support = np.zeros(len(self.time))
        for t in range(len(self.time)):
            self.mut_support[t] = (self.off_diag @ self.p[t, :])/self.p[t, :]
            self.ave_mut_support[t] = np.sum(self.off_diag*self.p[t, :])
        self.vdel_sq = moments.variance(self.mut_support, self.p)

        # Compute mean speeds
        self.ave_vloc_sq = np.zeros(len(self.time))
        self.ave_vdel_sq = np.zeros(len(self.time))
        for t in range(len(self.time)):
            self.ave_vloc_sq[t] = speed_var*(1-np.sum(self.p[t,:]**2))
            self.ave_vdel_sq[t] = self.mean_u_sq*(np.sum(1/self.p[t,:]) - self.N**2) \
                            + self.var_u*(np.sum(1/self.p[t,:]-self.N+1)*np.sum(self.p[t,:]**2) - 1)
            
        # Compute theoretical speed at equilibrium
        self.vsteady_sq = np.sum(self.p_eq*(speed_diag - np.sum(speed_diag*self.p_eq))**2)

    def compute_factors(self):
        """Compute H at equilibrium with and without the mutation variance terms."""

        # Compute localization factor from combination of Hill numbers
        self.H = np.sum(1/self.p_eq) - self.N**2 
        self.H = self.H/(1-np.sum(self.p_eq**2)) 
        self.H_full = (self.var_u/self.mean_u_sq)*np.sum(self.p_eq**2)*(np.sum(1/self.p_eq) -2*self.N) + (self.var_u/self.mean_u_sq)*(-self.N+2)
        self.H_full = self.H_full/(1-np.sum(self.p_eq**2))
        self.H_full = self.H_full + self.H

    def compute_degrees(self):
        """Compute the degree of localization at equilibrium according to different metrics."""
        
        # Compute normalized Shannon entropy
        self.shannon = -np.sum(self.p_eq*np.log(self.p_eq))
        self.shannon_norm = self.shannon/np.log(self.N)

        # Compute normalized effective richness
        self.R50 = 1
        sum = 0
        ordered_p_eq = np.sort(self.p_eq)[::-1]
        for freq in ordered_p_eq:
            sum += freq
            if sum >= 0.5:
                break 
            self.R50 += 1
        self.R50_norm = self.R50/(self.N/2)

        # Compute normalized participation ratio
        self.PR = 1/np.sum(self.p_eq**2)
        self.PR_norm = self.PR/self.N
    
    def compute_degrees_noneq(self):
        """Compute R50 over time."""

        self.R50_noneq = np.empty(len(self.time))

        for i in range(len(self.time)):
            for j in range(self.N):

                R50_noneq = 1
                sum = 0
                ordered_p_eq = np.sort(self.p[:, i])[::-1]
                for freq in ordered_p_eq:
                    sum += freq
                    if sum >= 0.5:
                        break 
                    R50_noneq += 1
                self.R50_noneq = R50_noneq
                self.R50_norm_noneq = self.R50_noneq/(self.N/2)

    def compute_eq_speeds(self, freq=None):
        """Compute speeds at equilibrium.

        Parameters
        ----------
        freq : arr, optional
            The frequencies at one time point with which to evaluate the approximate and exact speeds, by default None
        """

        if freq is None: # By default, use equilibrium frequencies
            freq = self.p_eq

        # Compute exact and approximate localization speeds
        self.vloc_sq_eq = np.sum(freq*(self.s**2)) - np.sum(self.s*freq)**2
        self.ave_vloc_sq_eq = self.var_s*(1-np.sum(freq**2))

        # Compute exact and approximate localization speeds
        ave_mut_support_eq = self.u @ freq
        self.vdel_sq_eq = np.sum((1/freq)*(ave_mut_support_eq**2)) - (ave_mut_support_eq.sum())**2
        self.ave_vdel_sq_eq = self.mean_u_sq*(np.sum(1/freq)-self.N**2)\
            + self.var_u*(np.sum(1/freq-2*self.N)*np.sum(freq**2) - self.N + 2)