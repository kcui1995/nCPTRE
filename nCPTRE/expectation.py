import numpy as np
try:
    from scipy.integrate import simps
except ImportError:
    from scipy.integrate import simpson as simps
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from nCPTRE.BCFCalculator import BCFCalculatorLinear
from nCPTRE.BCFCalculator import discrete_fourier_transform, reverse_discrete_fourier_transform
from nCPTRE.BCFCalculator import masked_scalar_correlation_function, remove_linear_baseline
from nCPTRE.BCFCalculator import coth, triu2symmetric, batch_triu2symmetric


class ExpectationValuePrep(BCFCalculatorLinear):
    """
    This class integrate the tools to calculate the bath averaged operator in polaron frame in the diabacit basis
    up to the first-order with respect to the system-bath coupling with Markov approximation
    We assume the operator linearly depends on the bath coordinates. 
    This can be used to calculate the expectation value of the operator together with the reduced density matrix
    However, currently we only implemented the zeroth order expression
    """
    def __init__(self, timesteps, system_Hamiltonian, observable, weighting_function=None, observable_name='observable'):
        """
        Input quantities:
        timesteps (1darray): timesteps where the system Hamiltonian is calculated
        observable (3darray): matrix representation of the observale in the diabatic basis calculated at the given time steps, the first dimension is the time and the last two dimensions are the matrix
        weighting_function (callable): weighting function used for partial polaron transformation, a callable function that takes exactly one parameter
        !!!NOTE!!! This code uses atomic units for all calculations, all default values and physical equations are given in a.u.
        """
        super().__init__(timesteps, system_Hamiltonian, weighting_function=weighting_function, Condon_approx=False)
        self.t_original = timesteps
        self.ntimesteps_original = len(self.t_original)

        self.observable_name = observable_name

        if weighting_function != None:
            self.weighting_function = weighting_function
        else:
            # default: no polaron transformation
            self.weighting_function = lambda x: 0

        # assert the observable is Hermitian (symmetric in this case)
        assert (observable == observable.transpose(0,2,1)).all()
        self.observable = observable[:, self.triu_indices_H[0], self.triu_indices_H[1]]


    def calc_mean_observable(self, save=True, filename='mean_{observable_name:s}'):
        self.mean_observable = np.zeros(self.n_unique_elements)
        for i in range(self.n_unique_elements):
            self.mean_observable[i] = np.mean(self.observable[:,i][self.mask[:,i]])

        if save:
            np.save(filename.format(observable_name=self.observable_name)+'.npy', self.mean_observable)

        return self.mean_observable


    def calc_observable_correlation_function(self, save=True, filename='{observable_name:s}_correlation_func', droplast=None, read=False):
        # Read from file to avoid repetitive calculations
        if read:
            data_tmp = np.load(filename.format(observable_name=self.observable_name)+'.npy')
            self.t_obs_cf = data_tmp[:,0]
            self.obs_cf = data_tmp[:,1:]
            self.ntimesteps_obs_cf = len(self.t_obs_cf) 

            return self.t_obs_cf, self.obs_cf

        # If droplast is some integer, then the last few entries in the calculated correlation function will be dropped
        # This is because the limited number of samples at long time when calculating the correlation function
        self.obs_cf = np.zeros([self.ntimesteps_original, self.n_unique_elements*self.n_unique_elements])
        for i in range(self.n_unique_elements):
            for j in range(self.n_unique_elements):
                if not ((self.observable[:,i] == 0).all() or (self.system_Hamiltonian[:,j] == 0).all()):
                    self.obs_cf[:,i*self.n_unique_elements+j] = masked_scalar_correlation_function(self.observable[:,i], self.system_Hamiltonian[:,j], self.mask[:,i], self.mask[:,j])

        if isinstance(droplast, int):
            self.obs_cf = self.obs_cf[:-droplast]
            self.t_obs_cf = self.t_original[:-droplast]
            self.ntimesteps_obs_cf = len(self.t_obs_cf) 
        
        if save:
            np.save(filename.format(observable_name=self.observable_name)+'.npy', np.column_stack((self.t_obs_cf, self.obs_cf)))

        return self.t_obs_cf, self.obs_cf


    def calc_observable_spectral_density_DFT(self, kBT=9.44e-4, omega=None, damping=True, gamma=1e-5, save=True, filename='{observable_name:s}_spectral_density_raw', read=False):
        # Read from file to avoid repetitive calculations
        if read:
            data_tmp = np.load(filename.format(observable_name=self.observable_name)+'.npy')
            self.omega_obs_J = data_tmp[:,0]
            self.obs_spectral_density = data_tmp[:,1:]

            return self.omega_obs_J, self.obs_spectral_density

        if np.all(omega != None):
            # make sure that omega starts from 0
            assert omega[0] == 0
            self.omega_obs_J = omega
        else:
            # The user may use any frequency array to calculate the spectral density
            # but if the spectral density is used for Redfield equation calculation
            # we must use the following spectral density
            # otherwise the resulted bcf will lose its periodicity 
            # and a constant baseline will appear in the hft, leading to failure to thermalization
            self.omega_obs_J = np.arange(self.ntimesteps_obs_cf//2)/(self.dt*self.ntimesteps_obs_cf)*2*np.pi

        # For a real function C(t), 
        # \int_0^\infty C(t) cos(\omega t) dt = Re \int_0^\infty C(t) exp(i\omega t) dt
        # the later can be calculated using dft
        # Default kBT corresponds to 298K
        # Default gamma corresponds to a broading of 13.8 cm^-1
        if damping and isinstance(gamma,float):
            damping_func = np.exp(-gamma*self.t_obs_cf)
        else:
            damping_func = 1

        self.obs_spectral_density = np.zeros([len(self.omega_obs_J), self.obs_cf.shape[-1]])
        for i in range(self.obs_cf.shape[-1]):
            if not (self.obs_cf[:,i] == 0).all():
                cos_transform = discrete_fourier_transform(self.obs_cf[:,i]*damping_func, self.t_obs_cf, self.omega_obs_J).real
                self.obs_spectral_density[:,i] = self.omega_obs_J/kBT*cos_transform

        if save:
            np.save(filename.format(observable_name=self.observable_name)+'.npy', np.column_stack((self.omega_obs_J, self.obs_spectral_density)))
        
        return self.omega_obs_J, self.obs_spectral_density


    def cleanup_observable_spectral_density(self, last=20, lowpass=-1, save=True, filename='{observable_name:s}_spectral_density_clean'):
        # remove the linear baseline in J's
        # for Jmm(omega), we also discard negative peaks because Jmm(omega) >= 0
        # use the last few entries in the spectrum to fit the linear baseline
        for idx_ijkl in range(self.obs_spectral_density.shape[-1]):
            idx_ij = idx_ijkl//self.n_unique_elements
            idx_kl = idx_ijkl%self.n_unique_elements
            new_spectrum = remove_linear_baseline(self.obs_spectral_density[:,idx_ijkl], last)
            self.obs_spectral_density[:,idx_ijkl] = new_spectrum

        # apply a low pass filter, set J=0 for all frequencies larger than self.omega[lowpass]
        for idx_ijkl in range(self.obs_spectral_density.shape[-1]):
            self.obs_spectral_density[lowpass:,idx_ijkl] = 0

        if save:
            np.save(filename.format(observable_name=self.observable_name)+'.npy', np.column_stack((self.omega_obs_J, self.obs_spectral_density)))

        return self.obs_spectral_density

    
    def calc_diagonal_correction(self):
        self.diagonal_correction = np.zeros(self.nstates)

        for i in range(self.nstates):
            idx_tmp = self.triu_indices_H_flatten.index(i*self.nstates+i)
            idx = idx_tmp*self.n_unique_elements+idx_tmp

            with np.errstate(divide='ignore', invalid='ignore'):
                integrand = self.obs_spectral_density[:,idx]/self.omega_obs_J * self.weighting_function(self.omega_obs_J)
            integrand[self.omega_obs_J==0] = 0 

            self.diagonal_correction[i] = -2*simps(integrand, self.omega_obs_J)/np.pi

        return self.diagonal_correction


    def calc_observable_Lambda_matrix(self):
        # Lambda matrix is also symmetric, only calculate the upper triangle
        self.obs_Lambda = np.ones(self.n_unique_elements)
        r,c = self.triu_indices_H
        for i,j in zip(r,c):
            idx_ij = self.triu_indices_H_flatten.index(i*self.nstates+j)
            idx_ii = self.triu_indices_H_flatten.index(i*self.nstates+i)
            idx_jj = self.triu_indices_H_flatten.index(j*self.nstates+j)

            idx_ijii = idx_ij*self.n_unique_elements+idx_ii
            idx_ijjj = idx_ij*self.n_unique_elements+idx_jj
           
            Oij = self.mean_observable[idx_ij]
            if i != j and Oij != 0:
                with np.errstate(divide='ignore', invalid='ignore'):
                    integrand = (self.obs_spectral_density[:,idx_ijii] + self.obs_spectral_density[:,idx_ijjj])/self.omega_obs_J * self.weighting_function(self.omega_obs_J)
                integrand[self.omega_obs_J==0] = 0
                integral = simps(integrand, self.omega_obs_J)
                self.obs_Lambda[idx_ij] = 1 - integral/np.pi/Oij

        return self.obs_Lambda


    def calc_zeroth_order_bath_averaged_observable(self, kBT=9.44e-4, save=True, filename='zeroth_order_bath_averaged_{observable_name:s}'):
        # One must calculate the correlation function and the spectral density first
        self.calc_mean_observable(save=False)
        self.calc_diagonal_correction()
        self.calc_observable_Lambda_matrix()
        self.calc_kappa_matrix(kBT)
        self.zeroth_order_bath_averaged_obs = self.mean_observable * self.obs_Lambda * self.kappa

        for i in range(self.nstates):
            idx = self.triu_indices_H_flatten.index(i*self.nstates+i)
            self.zeroth_order_bath_averaged_obs[idx] += self.diagonal_correction[i]

        if save:
            np.save(filename.format(observable_name=self.observable_name)+'.npy', self.zeroth_order_bath_averaged_obs)

        return self.zeroth_order_bath_averaged_obs
