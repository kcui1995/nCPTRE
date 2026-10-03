import numpy as np
try:
    from scipy.integrate import simps
except ImportError:
    from scipy.integrate import simpson as simps
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit


class SpectralDensityCalculator(object):
    """
    This class integrate the tools to calculate the classial bath correlation function 
    and spectral density, which are useful in simulating open quantum system
    """
    def __init__(self, timesteps, system_Hamiltonian, Condon_approx=False):
        """
        Input quantities:
        timesteps (1darray): timesteps where the system Hamiltonian is calculated
        system_Hamiltonian (2darray): system Hamiltonian calculated at the given time steps, the first dimension is the time and the last two dimensions are the Hamiltonian matrix
        weighting_function (callable): weighting function used for partial polaron transformation, a callable function that takes exactly one parameter
        Condon_approx (bool): whether include the off-diagaonal system-bath coupling
        !!!NOTE!!! This code uses atomic units for all calculations, all default values and physical equations are given in a.u.
        """
        assert len(timesteps) == system_Hamiltonian.shape[0]
        self.t = timesteps
        self.dt = timesteps[-1] - timesteps[-2]
        # reset time zero
        self.t -= self.t[0]
        self.ntimesteps, self.nstates, _ = system_Hamiltonian.shape

        # assert the Hamiltonian is Hermitian (symmetric in this case)
        assert (system_Hamiltonian == system_Hamiltonian.transpose(0,2,1)).all()
        # only use the upper triangle of the Hamiltonian for the subsequent calculations
        self.triu_indices_H = np.triu_indices(self.nstates)
        self.n_unique_elements = len(self.triu_indices_H[0])
        self.system_Hamiltonian = system_Hamiltonian[:, self.triu_indices_H[0], self.triu_indices_H[1]]

        r,c = self.triu_indices_H
        self.triu_indices_H_flatten = [i*self.nstates+j for i,j in zip(r,c)]
        
        self.Condon_approx = Condon_approx

        # Due to failed calculations at certain time steps, some data points of the Hamiltonian must be discarded
        # In a separate program to collect data, 0's are filled in these places
        # mask describes which points should be kept
        self.mask = (self.system_Hamiltonian[:,0] != 0)[:,None]*np.ones(self.n_unique_elements, dtype=bool)[None,:]

        # spectral density has the symmetry J_mn,kl = J_kl,mn
        # We also only store the upper triangular matrix for cf and J
        r,c = np.triu_indices(self.n_unique_elements)
        self.triu_indices_J_flatten = [i*self.n_unique_elements+j for i,j in zip(r,c)]


    def calc_mean_Hamiltonian(self, save=True, filename='mean_Hamiltonian'):
        self.mean_system_Hamiltonian = np.zeros(self.n_unique_elements)
        for i in range(self.n_unique_elements):
            self.mean_system_Hamiltonian[i] = np.mean(self.system_Hamiltonian[:,i][self.mask[:,i]])

        if save:
            np.save(f'{filename:s}.npy', self.mean_system_Hamiltonian)

        return self.mean_system_Hamiltonian


    def calc_classical_bath_correlation_function(self, save=True, filename='classical_bath_correlation_func', droplast=None, read=False):
        # Read from file to avoid repetitive calculations
        if read:
            data_tmp = np.load(f'{filename:s}.npy')
            self.t = data_tmp[:,0]
            self.ntimesteps = len(self.t)
            self.cf = data_tmp[:,1:]

            return self.t, self.cf

        # If droplast is some integer, then the last few entries in the calculated correlation function will be dropped
        # This is because the limited number of samples at long time when calculating the correlation function
        # only store the upper triangular matrix
        self.cf = np.zeros([self.ntimesteps, int(self.n_unique_elements*(self.n_unique_elements+1)/2)])
        for i in range(self.n_unique_elements):
            for j in range(i, self.n_unique_elements):
                if not ((self.system_Hamiltonian[:,i] == 0).all() or (self.system_Hamiltonian[:,j] == 0).all()):
                    self.cf[:,self.triu_indices_J_flatten.index(i*self.n_unique_elements+j)] = masked_scalar_correlation_function(self.system_Hamiltonian[:,i], self.system_Hamiltonian[:,j], self.mask[:,i], self.mask[:,j])

        if self.Condon_approx:
            # apply Condon approximation, set C[i,j,k,l] = 0 for i!=j or k!=l
            for idx_ijkl in range(self.cf.shape[-1]):
                idx_ij = self.triu_indices_J_flatten[idx_ijkl]//self.n_unique_elements
                idx_kl = self.triu_indices_J_flatten[idx_ijkl]%self.n_unique_elements
                i = self.triu_indices_H_flatten[idx_ij]//self.nstates
                j = self.triu_indices_H_flatten[idx_ij]%self.nstates
                k = self.triu_indices_H_flatten[idx_kl]//self.nstates
                l = self.triu_indices_H_flatten[idx_kl]%self.nstates
                if i != j or k != l:
                    self.cf[:,idx_ijkl] = 0

        if isinstance(droplast, int):
            self.cf = self.cf[:-droplast]
            self.t = self.t[:-droplast]
            self.ntimesteps -= droplast
        
        if save:
            np.save(f'{filename:s}.npy', np.column_stack((self.t, self.cf)))

        self.system_Hamiltonian_covariance = self.cf[0]

        return self.t, self.cf


    def calc_spectral_density_DFT(self, kBT=9.44e-4, omega=None, damping=True, gamma=1e-5, save=True, filename='spectral_density_raw', read=False):
        # Read from file to avoid repetitive calculations
        if read:
            data_tmp = np.load(f'{filename:s}.npy')
            self.omega = data_tmp[:,0]
            self.spectral_density = data_tmp[:,1:]

            return self.omega, self.spectral_density

        if np.all(omega != None):
            # make sure that omega starts from 0
            assert omega[0] == 0
            self.omega = omega
        else:
            # The user may use any frequency array to calculate the spectral density
            # but if the spectral density is used for Redfield equation calculation
            # we must use the following spectral density
            # otherwise the resulted bcf will lose its periodicity 
            # and a constant baseline will appear in the hft, leading to failure to thermalization
            self.omega = np.arange(self.ntimesteps//2)/(self.dt*self.ntimesteps)*2*np.pi

        # For a real function C(t), 
        # \int_0^\infty C(t) cos(\omega t) dt = Re \int_0^\infty C(t) exp(i\omega t) dt
        # the later can be calculated using dft
        # Default kBT corresponds to 298K
        # Default gamma corresponds to a broading of 13.8 cm^-1
        if damping and isinstance(gamma,float):
            damping_func = np.exp(-gamma*self.t)
        else:
            damping_func = 1

        self.spectral_density = np.zeros([len(self.omega), self.cf.shape[-1]])
        for i in range(self.cf.shape[-1]):
            if not (self.cf[:,i] == 0).all():
                cos_transform = discrete_fourier_transform(self.cf[:,i]*damping_func, self.t, self.omega).real
                self.spectral_density[:,i] = self.omega/kBT*cos_transform

        if save:
            np.save(f'{filename:s}.npy', np.column_stack((self.omega, self.spectral_density)))
        
        return self.omega, self.spectral_density


    def cleanup_spectral_density(self, last=20, lowpass=-1, save=True, filename='spectral_density_clean'):
        # remove the linear baseline in J's
        # for Jmm(omega), we also discard negative peaks because Jmm(omega) >= 0
        # use the last few entries in the spectrum to fit the linear baseline
        for idx_ijkl in range(self.spectral_density.shape[-1]):
            idx_ij = self.triu_indices_J_flatten[idx_ijkl]//self.n_unique_elements
            idx_kl = self.triu_indices_J_flatten[idx_ijkl]%self.n_unique_elements
            new_spectrum = remove_linear_baseline(self.spectral_density[:,idx_ijkl], last)
            if idx_ij == idx_kl:
                new_spectrum = np.where(new_spectrum >= 0, new_spectrum, 0)
            self.spectral_density[:,idx_ijkl] = new_spectrum

        # apply a low pass filter, set J=0 for all frequencies larger than self.omega[lowpass]
        for idx_ijkl in range(self.spectral_density.shape[-1]):
            self.spectral_density[lowpass:,idx_ijkl] = 0

        if save:
            np.save(f'{filename:s}.npy', np.column_stack((self.omega, self.spectral_density)))

        return self.spectral_density


    def add_solvent_contribution(self, kind='Debye', parameters=(5e-3, 1e-5), save=True, filename='spectral_density_w_solvent'):
        # add solvent contribution to the spectral density Jmm(omega)
        # This is useful when J is calculated from a MD simulation in gas phase.
        # If J is obtained from QM/MM simulation with explicit solvent, this step may be omitted
        # The same solvent spectral density will be added for all m states
        # One can choose among two model spectral densities, Ohmic and Debye (aka Drude-Lorentz). Debye spectral density is the default
        # The parameters is a tuple with length = 2, for Debye model they are the reorganization energy and relaxation constant in a.u.
        # default values corresponds to solvent reorganization energy of 0.14 eV and 2.4 ps relaxation time scale
        # For Ohmic spectral density, the parameters are reorganization energy and cutoff frequency in a.u.

        if kind == 'Debye':
            reorg_energy = parameters[0]
            gamma = parameters[1]
            solvent_spectral_density = 2*reorg_energy * (self.omega*gamma)/(self.omega**2+gamma**2)
            # define the value at omega=0 for J(omega)/omega, which will be used in reorganization energy calculation
            self.J_over_omega0 = 2*reorg_energy/gamma
        elif kind == 'Ohmic':
            reorg_energy = parameters[0]
            omega_cut = parameters[1]
            solvent_spectral_density = reorg_energy*np.pi*self.omega/omega_cut * np.exp(-self.omega/omega_cut)
            # define the value at omega=0 for J(omega)/omega, which will be used in reorganization energy calculation
            self.J_over_omega0 = reorg_energy*np.pi/omega_cut
        else:
            print('Requested solvent spectral density model is not implemented. The spectral density is unchanged')
            solvent_spectral_density = np.zeros_like(self.omega)

        for i in range(self.nstates):
            idx_tmp = self.triu_indices_H_flatten.index(i*self.nstates+i)
            idx = self.triu_indices_J_flatten.index(idx_tmp*self.n_unique_elements+idx_tmp)
            self.spectral_density[:,idx] = self.spectral_density[:,idx] + solvent_spectral_density

        if save:
            np.save(f'{filename:s}.npy', np.column_stack((self.omega, self.spectral_density)))

        return self.spectral_density

    
    def calc_reorganization_energy(self, save=True, filename='reorganization_energy'):
        self.reorganization_energy = np.zeros(self.nstates)

        if not hasattr(self, 'J_over_omega0'):
            self.J_over_omega0 = 0

        for i in range(self.nstates):
            idx_tmp = self.triu_indices_H_flatten.index(i*self.nstates+i)
            idx = self.triu_indices_J_flatten.index(idx_tmp*self.n_unique_elements+idx_tmp)

            with np.errstate(divide='ignore', invalid='ignore'):
                integrand = self.spectral_density[:,idx]/self.omega
            integrand[self.omega==0] = self.J_over_omega0

            self.reorganization_energy[i] = simps(integrand, self.omega)/np.pi

        if save:
            np.save(f'{filename:s}.npy', self.reorganization_energy)

        return self.reorganization_energy


class BCFCalculatorExp(SpectralDensityCalculator):
    """
    This class integrate the tools to calculate the quantum mechnical bath correlation function 
    It also inherents the methods for classical bath correlation function and spectral density calculation from the parent class
    The coded equations are specifically for the non-Condon partially polaron transformed Hamiltonian, where an exponential non-Condon term is assumed
    """
    def __init__(self, timesteps, system_Hamiltonian, weighting_function=None, Condon_approx=False):
        super().__init__(timesteps, system_Hamiltonian, Condon_approx)

        if weighting_function != None:
            self.weighting_function = weighting_function
        else:
            # default: no polaron transformation
            self.weighting_function = lambda x: 0


    def calc_spectral_density_DFT(self, kBT=9.44e-4, omega=None, damping=True, gamma=1e-5, save=True, filename='spectral_density_raw', read=False):
        # Read from file to avoid repetitive calculations
        if read:
            data_tmp = np.load(f'{filename:s}.npy')
            self.omega = data_tmp[:,0]
            self.spectral_density = data_tmp[:,1:]

            return self.omega, self.spectral_density

        # When an exponential non-Condon term is used, the spectral density should be calculated differently
        # But we will use the spectral density calculated in the usual way as starting point
        super().calc_spectral_density_DFT(kBT, omega, damping, gamma, save=False, read=False)
        self.calc_mean_Hamiltonian(save=False)

        if damping and isinstance(gamma,float):
            damping_func = np.exp(-gamma*self.t)
        else:
            damping_func = 1

        # first step, calculate the pre-exponential constant V_mn, the thermal average w_mn^cl, and J_mn,mn
        self.w_classical = np.ones_like(self.mean_system_Hamiltonian)
        for idx_ij in range(self.n_unique_elements):
            i = self.triu_indices_H_flatten[idx_ij]//self.nstates
            j = self.triu_indices_H_flatten[idx_ij]%self.nstates
            idx_ijij = self.triu_indices_J_flatten.index(idx_ij*self.n_unique_elements+idx_ij)
            aveVij = self.mean_system_Hamiltonian[idx_ij]
            if i != j and aveVij != 0:
                if not (self.cf[:,idx_ijij] == 0).all():
                    to_transform = np.log(1 + self.cf[:,idx_ijij]/aveVij**2)
                    if np.isnan(to_transform).any():
                        raise ValueError("ln(1+C(t)/V^2) contains NaNs, the exponential non-Condon approximation is invalid.")
                    cos_transform = discrete_fourier_transform(to_transform*damping_func, self.t, self.omega).real
                    Jij_over_aveVij2 = self.omega/kBT*cos_transform
                    # remove the linear baseline
                    Jij_over_aveVij2 = remove_linear_baseline(Jij_over_aveVij2, last=100)
                    Jij_over_aveVij2 = np.where(Jij_over_aveVij2 >= 0, Jij_over_aveVij2, 0)

                    with np.errstate(divide='ignore', invalid='ignore'):
                        integrand = Jij_over_aveVij2/self.omega
                    integrand[self.omega==0] = 0 
                    self.w_classical[idx_ij] = np.exp(kBT/np.pi*simps(integrand, self.omega))

        # recalculate the spectral density
        for idx_ijkl in range(self.cf.shape[-1]):
            idx_ij = self.triu_indices_J_flatten[idx_ijkl]//self.n_unique_elements
            idx_kl = self.triu_indices_J_flatten[idx_ijkl]%self.n_unique_elements
            i = self.triu_indices_H_flatten[idx_ij]//self.nstates
            j = self.triu_indices_H_flatten[idx_ij]%self.nstates
            k = self.triu_indices_H_flatten[idx_kl]//self.nstates
            l = self.triu_indices_H_flatten[idx_kl]%self.nstates
            if i==j and k==l:
                continue
            elif i==j and k!=l:
                self.spectral_density[:,idx_ijkl] /= self.w_classical[idx_kl]
            elif i!=j and k==l:
                self.spectral_density[:,idx_ijkl] /= self.w_classical[idx_ij]
            elif i!=j and k!=l:
                aveVij = self.mean_system_Hamiltonian[idx_ij]
                aveVkl = self.mean_system_Hamiltonian[idx_kl]
                to_transform = np.log(1 + self.cf[:,idx_ijkl]/aveVij/aveVkl)
                cos_transform = discrete_fourier_transform(to_transform*damping_func, self.t, self.omega).real
                self.spectral_density[:,idx_ijkl] = self.omega/kBT * aveVij*aveVkl/self.w_classical[idx_ij]/self.w_classical[idx_kl] * cos_transform

        if save:
            np.save(f'{filename:s}.npy', np.column_stack((self.omega, self.spectral_density)))
        
        return self.omega, self.spectral_density


    def calc_transformed_reorganization_energy(self, save=True, filename='transformed_reorganization_energy'):
        # reorganization energy after partial polaron transformation
        self.transformed_reorganization_energy = np.zeros(self.nstates)

        if not hasattr(self, 'J_over_omega0'):
            self.J_over_omega0 = 0

        for i in range(self.nstates):
            idx_tmp = self.triu_indices_H_flatten.index(i*self.nstates+i)
            idx = self.triu_indices_J_flatten.index(idx_tmp*self.n_unique_elements+idx_tmp)

            with np.errstate(divide='ignore', invalid='ignore'):
                integrand = self.spectral_density[:,idx]/self.omega
            integrand[self.omega==0] = self.J_over_omega0
            integrand *= (1-self.weighting_function(self.omega))**2

            self.transformed_reorganization_energy[i] = simps(integrand, self.omega)/np.pi

        if save:
            np.save(f'{filename:s}.npy', self.transformed_reorganization_energy)

        return self.transformed_reorganization_energy


    def rescale_coupling(self, kBT=9.44e-4):
        # We calculated the arithmetic mean of the couplings in the Hamiltonian
        # These are not the V_mn used in the theory, but equal to Vmn*w_mn^cl 
        # Since the arithmetic mean will not be used any more after recalculating the spectral density
        # We rescale the coupling in self.mean_system_Hamiltonian so that the off-diagonal elements are Vmn

        self.mean_system_Hamiltonian /= self.w_classical

        return self.mean_system_Hamiltonian


    def calc_Lambda_matrix(self, kBT=9.44e-4):
        # Lambda matrix is also symmetric, only calculate the upper triangle
        self.Lambda = np.ones(self.n_unique_elements)
        r,c = self.triu_indices_H
        for i,j in zip(r,c):
            idx_ij = self.triu_indices_H_flatten.index(i*self.nstates+j)
            idx_ii = self.triu_indices_H_flatten.index(i*self.nstates+i)
            idx_jj = self.triu_indices_H_flatten.index(j*self.nstates+j)

            idx_ijii = self.triu_indices_J_flatten.index(idx_ii*self.n_unique_elements+idx_ij)
            idx_ijjj = self.triu_indices_J_flatten.index(idx_ij*self.n_unique_elements+idx_jj)
            if self.mean_system_Hamiltonian[idx_ij] != 0 and i != j:
                Vij = self.mean_system_Hamiltonian[idx_ij]
                with np.errstate(divide='ignore', invalid='ignore'):
                    integrand = (self.spectral_density[:,idx_ijii] + self.spectral_density[:,idx_ijjj])/self.omega * self.weighting_function(self.omega)
                integrand[self.omega==0] = 0
                integral = simps(integrand, self.omega)
                self.Lambda[idx_ij] = np.exp(-integral/Vij/np.pi)

        return self.Lambda
    

    def calc_kappa_matrix(self, kBT=9.44e-4):
        # kappa matrix is also symmetric, only calculate the upper triangle
        self.kappa = np.ones(self.n_unique_elements)
        r,c = self.triu_indices_H
        for i,j in zip(r,c):
            idx_ij = self.triu_indices_H_flatten.index(i*self.nstates+j)
            idx_ii = self.triu_indices_H_flatten.index(i*self.nstates+i)
            idx_jj = self.triu_indices_H_flatten.index(j*self.nstates+j)

            idx_ijij = self.triu_indices_J_flatten.index(idx_ij*self.n_unique_elements+idx_ij)
            idx_iiii = self.triu_indices_J_flatten.index(idx_ii*self.n_unique_elements+idx_ii)
            idx_jjjj = self.triu_indices_J_flatten.index(idx_jj*self.n_unique_elements+idx_jj)
            idx_iijj = self.triu_indices_J_flatten.index(idx_ii*self.n_unique_elements+idx_jj)

            with np.errstate(divide='ignore', invalid='ignore'):
                integrand = -(self.spectral_density[:,idx_iiii] + self.spectral_density[:,idx_jjjj] - 2*self.spectral_density[:,idx_iijj])/self.omega**2 * (self.weighting_function(self.omega))**2
                if self.mean_system_Hamiltonian[idx_ij] != 0 and i != j:
                    Vij = self.mean_system_Hamiltonian[idx_ij]
                    integrand += self.spectral_density[:,idx_ijij]/Vij/Vij
                integrand *= coth(self.omega/kBT/2)
            integrand[self.omega==0] = 0
            integral = simps(integrand, self.omega)
            self.kappa[idx_ij] = np.exp(integral/2/np.pi)

        return self.kappa


    def calc_transformed_system_Hamiltonian(self, kBT=9.44e-4, save=True, filename='transformed_system_Hamiltonian'):
        self.calc_mean_Hamiltonian(save=False)
        self.rescale_coupling(kBT)
        self.calc_Lambda_matrix(kBT)
        self.calc_kappa_matrix(kBT)
        self.transformed_system_Hamiltonian = self.mean_system_Hamiltonian * self.Lambda * self.kappa

        self.calc_reorganization_energy(save=False)
        self.calc_transformed_reorganization_energy(save=False)

        for i in range(self.nstates):
            idx = self.triu_indices_H_flatten.index(i*self.nstates+i)
            self.transformed_system_Hamiltonian[idx] += (self.transformed_reorganization_energy[i] - self.reorganization_energy[i])

        if save:
            np.save(f'{filename:s}.npy', self.transformed_system_Hamiltonian)

        return self.transformed_system_Hamiltonian


    def calc_transformed_bath_correlation_function_DFT(self, kBT=9.44e-4, t_bcf=None, save=True, filename='transformed_bath_correlation_function', read=False):
        # calculate the quantum mechanical bath correlation function from the spectral densities
        # a different time series may be used
        # default temperature = 298K

        # Read from file to avoid repetitive calculations
        if read:
            data_tmp = np.load(f'{filename:s}.npy')
            self.t_bcf = data_tmp[:,0]
            self.bcf = data_tmp[:,1:]
            self.bcf = self.bcf.reshape(len(self.t_bcf), self.nstates, self.nstates, self.nstates, self.nstates)

            return self.t_bcf, self.bcf

        if np.all(t_bcf != None):
            self.t_bcf = t_bcf
        else:
            self.t_bcf = self.t

        # The bath correlation function DOES NOT have the same symmetry as the spectral density,
        # Specifically, C[ij,kl] != C[kl,ij], C[ij,kl] != C[ji,lk]
        # Rather, the bath correlation function has the following symmetry:
        # C[ij,kl](t) = C[lk,ji](-t).conjugate()
        # We store all nstates**4 elements of the bath correlation function 
        self.bcf = np.zeros((len(self.t_bcf), self.nstates, self.nstates, self.nstates, self.nstates), dtype=complex)
        
        # case 1: i=j, k=l
        for i in range(self.nstates):
            for k in range(self.nstates):
                idx_ii = self.triu_indices_H_flatten.index(i*self.nstates+i)
                idx_kk = self.triu_indices_H_flatten.index(k*self.nstates+k)
                idx_iikk = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_kk])*self.n_unique_elements+np.max([idx_ii,idx_kk]))

                with np.errstate(divide='ignore', invalid='ignore'):
                    integrand = self.spectral_density[:,idx_iikk]*coth(self.omega/kBT/2)*(1-self.weighting_function(self.omega))**2
                integrand[self.omega==0] = 0
                # equations coded in atomic units
                bcf_real = 2*reverse_discrete_fourier_transform(integrand, self.omega, self.t_bcf).real
                bcf_imag = 2*reverse_discrete_fourier_transform(self.spectral_density[:,idx_iikk]*(1-self.weighting_function(self.omega))**2, self.omega, self.t_bcf).imag
                self.bcf[:,i,i,k,k] = bcf_real + 1j*bcf_imag

        # case 2: i=j, k!=l and i!=j, k=l
        psi_ikl = np.zeros((len(self.omega), self.nstates, self.nstates, self.nstates))
        for i in range(self.nstates):
            for k in range(self.nstates):
                for l in range(k,self.nstates):
                    idx_ii = self.triu_indices_H_flatten.index(i*self.nstates+i)
                    idx_kk = self.triu_indices_H_flatten.index(k*self.nstates+k)
                    idx_ll = self.triu_indices_H_flatten.index(l*self.nstates+l)
                    idx_kl = self.triu_indices_H_flatten.index(np.min([k,l])*self.nstates+np.max([k,l]))

                    idx_iikk = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_kk])*self.n_unique_elements+np.max([idx_ii,idx_kk]))
                    idx_iill = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_ll])*self.n_unique_elements+np.max([idx_ii,idx_ll]))
                    idx_iikl = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_kl])*self.n_unique_elements+np.max([idx_ii,idx_kl]))

                    if k != l:
                        with np.errstate(divide='ignore', invalid='ignore'):
                            psi_ikl[:,i,k,l] = (self.spectral_density[:,idx_iikk] - self.spectral_density[:,idx_iill])/self.omega * self.weighting_function(self.omega)*(1-self.weighting_function(self.omega))
                        psi_ikl[:,i,k,l][self.omega==0] = 0
                        psi_ikl[:,i,l,k] = -psi_ikl[:,i,k,l] 
                        Vkl = self.mean_system_Hamiltonian[idx_kl]
                        if Vkl != 0:
                            psi_ikl[:,i,k,l] += self.spectral_density[:,idx_iikl]/Vkl*(1-self.weighting_function(self.omega))
                            psi_ikl[:,i,l,k] += self.spectral_density[:,idx_iikl]/Vkl*(1-self.weighting_function(self.omega))

                        with np.errstate(divide='ignore', invalid='ignore'):
                            integrand_term1_ikl = 1/(1-np.exp(-self.omega/kBT)) * psi_ikl[:,i,k,l] 
                            integrand_term1_ilk = 1/(1-np.exp(-self.omega/kBT)) * psi_ikl[:,i,l,k] 
                            integrand_term2_ikl = np.exp(-self.omega/kBT)/(1-np.exp(-self.omega/kBT)) * psi_ikl[:,i,k,l] 
                            integrand_term2_ilk = np.exp(-self.omega/kBT)/(1-np.exp(-self.omega/kBT)) * psi_ikl[:,i,l,k] 
                        integrand_term1_ikl[self.omega==0] = 0
                        integrand_term1_ilk[self.omega==0] = 0
                        integrand_term2_ikl[self.omega==0] = 0
                        integrand_term2_ilk[self.omega==0] = 0

                        M_ikl = 2*reverse_discrete_fourier_transform(integrand_term1_ikl, self.omega, self.t_bcf)
                        M_ikl += 2*reverse_discrete_fourier_transform(integrand_term2_ilk, self.omega, self.t_bcf).conjugate()

                        M_ilk = 2*reverse_discrete_fourier_transform(integrand_term1_ilk, self.omega, self.t_bcf)
                        M_ilk += 2*reverse_discrete_fourier_transform(integrand_term2_ikl, self.omega, self.t_bcf).conjugate()

                        self.bcf[:,i,i,k,l] = self.transformed_system_Hamiltonian[idx_kl]*M_ikl
                        self.bcf[:,i,i,l,k] = self.transformed_system_Hamiltonian[idx_kl]*M_ilk
                        self.bcf[:,k,l,i,i] = self.transformed_system_Hamiltonian[idx_kl]*M_ilk
                        self.bcf[:,l,k,i,i] = self.transformed_system_Hamiltonian[idx_kl]*M_ikl

        # case 3: i!=j, k!=l
        phi_ijkl = np.zeros((len(self.omega), self.nstates, self.nstates, self.nstates, self.nstates))
        for i in range(self.nstates):
            for j in range(self.nstates):
                for k in range(self.nstates):
                    for l in range(self.nstates):
                        idx_ii = self.triu_indices_H_flatten.index(i*self.nstates+i)
                        idx_jj = self.triu_indices_H_flatten.index(j*self.nstates+j)
                        idx_kk = self.triu_indices_H_flatten.index(k*self.nstates+k)
                        idx_ll = self.triu_indices_H_flatten.index(l*self.nstates+l)
                        idx_ij = self.triu_indices_H_flatten.index(np.min([i,j])*self.nstates+np.max([i,j]))
                        idx_kl = self.triu_indices_H_flatten.index(np.min([k,l])*self.nstates+np.max([k,l]))

                        idx_ijkl = self.triu_indices_J_flatten.index(np.min([idx_ij,idx_kl])*self.n_unique_elements+np.max([idx_ij,idx_kl]))

                        idx_iikl = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_kl])*self.n_unique_elements+np.max([idx_ii,idx_kl]))
                        idx_jjkl = self.triu_indices_J_flatten.index(np.min([idx_jj,idx_kl])*self.n_unique_elements+np.max([idx_jj,idx_kl]))
                        idx_kkij = self.triu_indices_J_flatten.index(np.min([idx_kk,idx_ij])*self.n_unique_elements+np.max([idx_kk,idx_ij]))
                        idx_llij = self.triu_indices_J_flatten.index(np.min([idx_ll,idx_ij])*self.n_unique_elements+np.max([idx_ll,idx_ij]))

                        idx_iikk = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_kk])*self.n_unique_elements+np.max([idx_ii,idx_kk]))
                        idx_jjll = self.triu_indices_J_flatten.index(np.min([idx_jj,idx_ll])*self.n_unique_elements+np.max([idx_jj,idx_ll]))
                        idx_jjkk = self.triu_indices_J_flatten.index(np.min([idx_jj,idx_kk])*self.n_unique_elements+np.max([idx_jj,idx_kk]))
                        idx_iill = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_ll])*self.n_unique_elements+np.max([idx_ii,idx_ll]))

                        if i != j and k != l:
                            Vij = self.mean_system_Hamiltonian[idx_ij]
                            Vkl = self.mean_system_Hamiltonian[idx_kl]
                            with np.errstate(divide='ignore', invalid='ignore'):
                                phi_ijkl[:,i,j,k,l] = -(self.spectral_density[:,idx_iikk]+self.spectral_density[:,idx_jjll]-self.spectral_density[:,idx_jjkk]-self.spectral_density[:,idx_iill])/self.omega**2
                                phi_ijkl[:,i,j,k,l] *= (self.weighting_function(self.omega))**2
                                if Vkl != 0:
                                    phi_ijkl[:,i,j,k,l] += self.weighting_function(self.omega) * (self.spectral_density[:,idx_iikl]-self.spectral_density[:,idx_jjkl])/self.omega/Vkl
                                if Vij != 0:
                                    phi_ijkl[:,i,j,k,l] -= self.weighting_function(self.omega) * (self.spectral_density[:,idx_kkij]-self.spectral_density[:,idx_llij])/self.omega/Vij
                                if Vkl != 0 and Vij != 0:
                                    phi_ijkl[:,i,j,k,l] += self.spectral_density[:,idx_ijkl]/Vij/Vkl
                            phi_ijkl[:,i,j,k,l][self.omega==0] = 0

        for i in range(self.nstates):
            for j in range(self.nstates):
                for k in range(self.nstates):
                    for l in range(self.nstates):
                        idx_ij = self.triu_indices_H_flatten.index(np.min([i,j])*self.nstates+np.max([i,j]))
                        idx_kl = self.triu_indices_H_flatten.index(np.min([k,l])*self.nstates+np.max([k,l]))

                        if i != j and k != l:
                            with np.errstate(divide='ignore', invalid='ignore'):
                                integrand_term1 = np.exp(-self.omega/kBT)/(1-np.exp(-self.omega/kBT)) * phi_ijkl[:,i,j,k,l] 
                                integrand_term2 = 1/(1-np.exp(-self.omega/kBT)) * phi_ijkl[:,k,l,i,j] 
                            integrand_term1[self.omega==0] = 0
                            integrand_term2[self.omega==0] = 0

                            K_ijkl = -2*reverse_discrete_fourier_transform(integrand_term1, self.omega, self.t_bcf).conjugate()
                            K_ijkl -= 2*reverse_discrete_fourier_transform(integrand_term2, self.omega, self.t_bcf)

                            self.bcf[:,i,j,k,l] = self.transformed_system_Hamiltonian[idx_ij]*self.transformed_system_Hamiltonian[idx_kl]*(np.exp(-K_ijkl) - 1)
        
        if save:
            np.save(f'{filename:s}.npy', np.column_stack((self.t_bcf, self.bcf.reshape(len(self.t_bcf), self.nstates**4))))

        return self.bcf


class BCFCalculatorLinear(SpectralDensityCalculator):
    """
    This class integrate the tools to calculate the quantum mechnical bath correlation function 
    It also inherents the methods for classical bath correlation function and spectral density calculation from the parent class
    The coded equations are specifically for the non-Condon partially polaron transformed Hamiltonian, where linear non-Condon term is assumed
    """
    def __init__(self, timesteps, system_Hamiltonian, weighting_function=None, Condon_approx=False):
        super().__init__(timesteps, system_Hamiltonian, Condon_approx)

        if weighting_function != None:
            self.weighting_function = weighting_function
        else:
            # default: no polaron transformation
            self.weighting_function = lambda x: 0


    def calc_transformed_reorganization_energy(self, save=True, filename='transformed_reorganization_energy'):
        # reorganization energy after partial polaron transformation
        self.transformed_reorganization_energy = np.zeros(self.nstates)

        if not hasattr(self, 'J_over_omega0'):
            self.J_over_omega0 = 0

        for i in range(self.nstates):
            idx_tmp = self.triu_indices_H_flatten.index(i*self.nstates+i)
            idx = self.triu_indices_J_flatten.index(idx_tmp*self.n_unique_elements+idx_tmp)

            with np.errstate(divide='ignore', invalid='ignore'):
                integrand = self.spectral_density[:,idx]/self.omega
            integrand[self.omega==0] = self.J_over_omega0
            integrand *= (1-self.weighting_function(self.omega))**2

            self.transformed_reorganization_energy[i] = simps(integrand, self.omega)/np.pi

        if save:
            np.save(f'{filename:s}.npy', self.transformed_reorganization_energy)

        return self.transformed_reorganization_energy


    def calc_Lambda_matrix(self, kBT=9.44e-4):
        # Lambda matrix is also symmetric, only calculate the upper triangle
        self.Lambda = np.ones(self.n_unique_elements)
        r,c = self.triu_indices_H
        for i,j in zip(r,c):
            idx_ij = self.triu_indices_H_flatten.index(i*self.nstates+j)
            idx_ii = self.triu_indices_H_flatten.index(i*self.nstates+i)
            idx_jj = self.triu_indices_H_flatten.index(j*self.nstates+j)

            idx_ijii = self.triu_indices_J_flatten.index(idx_ii*self.n_unique_elements+idx_ij)
            idx_ijjj = self.triu_indices_J_flatten.index(idx_ij*self.n_unique_elements+idx_jj)
            if self.mean_system_Hamiltonian[idx_ij] != 0 and i != j:
                Vij = self.mean_system_Hamiltonian[idx_ij]
                with np.errstate(divide='ignore', invalid='ignore'):
                    integrand = (self.spectral_density[:,idx_ijii] + self.spectral_density[:,idx_ijjj])/self.omega * self.weighting_function(self.omega)
                integrand[self.omega==0] = 0
                integral = simps(integrand, self.omega)
                self.Lambda[idx_ij] = 1 - integral/Vij/np.pi

        return self.Lambda
    

    def calc_kappa_matrix(self, kBT=9.44e-4):
        # kappa matrix is also symmetric, only calculate the upper triangle
        self.kappa = np.ones(self.n_unique_elements)
        r,c = self.triu_indices_H
        for i,j in zip(r,c):
            idx_ij = self.triu_indices_H_flatten.index(i*self.nstates+j)
            idx_ii = self.triu_indices_H_flatten.index(i*self.nstates+i)
            idx_jj = self.triu_indices_H_flatten.index(j*self.nstates+j)

            idx_iiii = self.triu_indices_J_flatten.index(idx_ii*self.n_unique_elements+idx_ii)
            idx_jjjj = self.triu_indices_J_flatten.index(idx_jj*self.n_unique_elements+idx_jj)
            idx_iijj = self.triu_indices_J_flatten.index(idx_ii*self.n_unique_elements+idx_jj)

            with np.errstate(divide='ignore', invalid='ignore'):
                integrand = -(self.spectral_density[:,idx_iiii] + self.spectral_density[:,idx_jjjj] - 2*self.spectral_density[:,idx_iijj])/self.omega**2 * (self.weighting_function(self.omega))**2
                integrand *= coth(self.omega/kBT/2)
            integrand[self.omega==0] = 0
            integral = simps(integrand, self.omega)
            self.kappa[idx_ij] = np.exp(integral/2/np.pi)

        return self.kappa


    def calc_transformed_system_Hamiltonian(self, kBT=9.44e-4, save=True, filename='transformed_system_Hamiltonian'):
        self.calc_mean_Hamiltonian(save=False)
        self.calc_Lambda_matrix(kBT)
        self.calc_kappa_matrix(kBT)
        self.transformed_system_Hamiltonian = self.mean_system_Hamiltonian * self.Lambda * self.kappa

        self.calc_reorganization_energy(save=False)
        self.calc_transformed_reorganization_energy(save=False)

        for i in range(self.nstates):
            idx = self.triu_indices_H_flatten.index(i*self.nstates+i)
            self.transformed_system_Hamiltonian[idx] += (self.transformed_reorganization_energy[i] - self.reorganization_energy[i])

        if save:
            np.save(f'{filename:s}.npy', self.transformed_system_Hamiltonian)

        return self.transformed_system_Hamiltonian


    def calc_transformed_bath_correlation_function_DFT(self, kBT=9.44e-4, t_bcf=None, save=True, filename='transformed_bath_correlation_function', read=False):
        # calculate the quantum mechanical bath correlation function from the spectral densities
        # a different time series may be used
        # default temperature = 298K

        # Read from file to avoid repetitive calculations
        if read:
            data_tmp = np.load(f'{filename:s}.npy')
            self.t_bcf = data_tmp[:,0]
            self.bcf = data_tmp[:,1:]
            self.bcf = self.bcf.reshape(len(self.t_bcf), self.nstates, self.nstates, self.nstates, self.nstates)

            return self.t_bcf, self.bcf

        if np.all(t_bcf != None):
            self.t_bcf = t_bcf
        else:
            self.t_bcf = self.t

        # The bath correlation function DOES NOT have the same symmetry as the spectral density,
        # Specifically, C[ij,kl] != C[kl,ij], C[ij,kl] != C[ji,lk]
        # Rather, the bath correlation function has the following symmetry:
        # C[ij,kl](t) = C[lk,ji](-t).conjugate()
        # This symmetry does not save any computational cost or storage, so it is not used
        # Our implementation obeys this symmetry within numerical accuracy 
        # Therefore, we must store all nstates**4 elements of the bath correlation function 
        self.bcf = np.zeros((len(self.t_bcf), self.nstates, self.nstates, self.nstates, self.nstates), dtype=complex)
        
        # case 1: i=j, k=l
        for i in range(self.nstates):
            for k in range(self.nstates):
                idx_ii = self.triu_indices_H_flatten.index(i*self.nstates+i)
                idx_kk = self.triu_indices_H_flatten.index(k*self.nstates+k)
                idx_iikk = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_kk])*self.n_unique_elements+np.max([idx_ii,idx_kk]))

                with np.errstate(divide='ignore', invalid='ignore'):
                    integrand = self.spectral_density[:,idx_iikk]*coth(self.omega/kBT/2)*(1-self.weighting_function(self.omega))**2
                integrand[self.omega==0] = 0
                # equations coded in atomic units
                bcf_real = 2*reverse_discrete_fourier_transform(integrand, self.omega, self.t_bcf).real
                bcf_imag = 2*reverse_discrete_fourier_transform(self.spectral_density[:,idx_iikk]*(1-self.weighting_function(self.omega))**2, self.omega, self.t_bcf).imag
                self.bcf[:,i,i,k,k] = bcf_real + 1j*bcf_imag


        # case 2: i=j, k!=l and i!=j, k=l
        I1_kli = np.zeros((len(self.t_bcf), self.nstates, self.nstates, self.nstates), dtype=complex)
        C1_ikl = np.zeros((len(self.t_bcf), self.nstates, self.nstates, self.nstates), dtype=complex)
        for i in range(self.nstates):
            for k in range(self.nstates):
                for l in range(k,self.nstates):
                    idx_ii = self.triu_indices_H_flatten.index(i*self.nstates+i)
                    idx_kk = self.triu_indices_H_flatten.index(k*self.nstates+k)
                    idx_ll = self.triu_indices_H_flatten.index(l*self.nstates+l)
                    idx_kl = self.triu_indices_H_flatten.index(np.min([k,l])*self.nstates+np.max([k,l]))

                    idx_iikk = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_kk])*self.n_unique_elements+np.max([idx_ii,idx_kk]))
                    idx_iill = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_ll])*self.n_unique_elements+np.max([idx_ii,idx_ll]))
                    idx_iikl = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_kl])*self.n_unique_elements+np.max([idx_ii,idx_kl]))

                    if k != l:
                        with np.errstate(divide='ignore', invalid='ignore'):
                            I1_integrand_re = (self.spectral_density[:,idx_iikk]-self.spectral_density[:,idx_iill])/self.omega
                            I1_integrand_re *= (self.weighting_function(self.omega)*(1-self.weighting_function(self.omega)))
                            I1_integrand_im = I1_integrand_re * coth(self.omega/kBT/2)

                            C1_integrand_im = self.spectral_density[:,idx_iikl] * (1-self.weighting_function(self.omega))
                            C1_integrand_re = C1_integrand_im * coth(self.omega/kBT/2)

                        I1_integrand_re[self.omega==0] = 0
                        I1_integrand_im[self.omega==0] = 0
                        C1_integrand_re[self.omega==0] = 0
                        C1_integrand_im[self.omega==0] = 0

                        I1_kli[:,k,l,i] = 2*reverse_discrete_fourier_transform(I1_integrand_re, self.omega, self.t_bcf).real
                        I1_kli[:,k,l,i] += 2j*reverse_discrete_fourier_transform(I1_integrand_im, self.omega, self.t_bcf).imag
                        C1_ikl[:,i,k,l] = 2*reverse_discrete_fourier_transform(C1_integrand_re, self.omega, self.t_bcf).real
                        C1_ikl[:,i,k,l] += 2j*reverse_discrete_fourier_transform(C1_integrand_im, self.omega, self.t_bcf).imag

                        I1_kli[:,l,k,i] = -I1_kli[:,k,l,i]
                        C1_ikl[:,i,l,k] = C1_ikl[:,i,k,l]

        for i in range(self.nstates):
            for k in range(self.nstates):
                for l in range(self.nstates):
                    idx_kl = self.triu_indices_H_flatten.index(np.min([k,l])*self.nstates+np.max([k,l]))
                    if k != l:
                        V_tilde_kl = self.transformed_system_Hamiltonian[idx_kl]
                        kappa_kl = self.kappa[idx_kl]
                        self.bcf[:,i,i,k,l] = V_tilde_kl * I1_kli[:,k,l,i] + kappa_kl * C1_ikl[:,i,k,l]
                        self.bcf[:,k,l,i,i] = V_tilde_kl * I1_kli[:,l,k,i] + kappa_kl * C1_ikl[:,i,k,l]


        # case 3: i!=j, k!=l
        L_ijkl = np.zeros((len(self.t_bcf), self.nstates, self.nstates, self.nstates, self.nstates), dtype=complex)
        I0_ijkl = np.zeros((len(self.t_bcf), self.nstates, self.nstates, self.nstates, self.nstates), dtype=complex)
        C0_ijkl = np.zeros((len(self.t_bcf), self.nstates, self.nstates, self.nstates, self.nstates), dtype=complex)
        for i in range(self.nstates):
            for j in range(self.nstates):
                for k in range(self.nstates):
                    for l in range(self.nstates):
                        idx_ii = self.triu_indices_H_flatten.index(i*self.nstates+i)
                        idx_jj = self.triu_indices_H_flatten.index(j*self.nstates+j)
                        idx_kk = self.triu_indices_H_flatten.index(k*self.nstates+k)
                        idx_ll = self.triu_indices_H_flatten.index(l*self.nstates+l)
                        idx_ij = self.triu_indices_H_flatten.index(np.min([i,j])*self.nstates+np.max([i,j]))
                        idx_kl = self.triu_indices_H_flatten.index(np.min([k,l])*self.nstates+np.max([k,l]))

                        idx_ijkl = self.triu_indices_J_flatten.index(np.min([idx_ij,idx_kl])*self.n_unique_elements+np.max([idx_ij,idx_kl]))

                        idx_iikl = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_kl])*self.n_unique_elements+np.max([idx_ii,idx_kl]))
                        idx_jjkl = self.triu_indices_J_flatten.index(np.min([idx_jj,idx_kl])*self.n_unique_elements+np.max([idx_jj,idx_kl]))

                        idx_iikk = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_kk])*self.n_unique_elements+np.max([idx_ii,idx_kk]))
                        idx_jjll = self.triu_indices_J_flatten.index(np.min([idx_jj,idx_ll])*self.n_unique_elements+np.max([idx_jj,idx_ll]))
                        idx_jjkk = self.triu_indices_J_flatten.index(np.min([idx_jj,idx_kk])*self.n_unique_elements+np.max([idx_jj,idx_kk]))
                        idx_iill = self.triu_indices_J_flatten.index(np.min([idx_ii,idx_ll])*self.n_unique_elements+np.max([idx_ii,idx_ll]))

                        if i != j and k != l:
                            with np.errstate(divide='ignore', invalid='ignore'):
                                L_integrand_im = (self.spectral_density[:,idx_iikk]+self.spectral_density[:,idx_jjll]-self.spectral_density[:,idx_jjkk]-self.spectral_density[:,idx_iill])/self.omega**2
                                L_integrand_im *= (self.weighting_function(self.omega))**2
                                L_integrand_re = L_integrand_im * coth(self.omega/kBT/2)

                                I0_integrand_re = self.weighting_function(self.omega) * (self.spectral_density[:,idx_iikl]-self.spectral_density[:,idx_jjkl])/self.omega
                                I0_integrand_im = I0_integrand_re * coth(self.omega/kBT/2)

                                C0_integrand_re = self.spectral_density[:,idx_ijkl] * coth(self.omega/kBT/2)

                            L_integrand_re[self.omega==0] = 0
                            L_integrand_im[self.omega==0] = 0
                            I0_integrand_re[self.omega==0] = 0
                            I0_integrand_im[self.omega==0] = 0
                            C0_integrand_re[self.omega==0] = 0

                            L_ijkl[:,i,j,k,l] = 2*reverse_discrete_fourier_transform(L_integrand_re, self.omega, self.t_bcf).real
                            L_ijkl[:,i,j,k,l] += 2j*reverse_discrete_fourier_transform(L_integrand_im, self.omega, self.t_bcf).imag
                            I0_ijkl[:,i,j,k,l] = 2*reverse_discrete_fourier_transform(I0_integrand_re, self.omega, self.t_bcf).real
                            I0_ijkl[:,i,j,k,l] += 2j*reverse_discrete_fourier_transform(I0_integrand_im, self.omega, self.t_bcf).imag
                            C0_ijkl[:,i,j,k,l] = 2*reverse_discrete_fourier_transform(C0_integrand_re, self.omega, self.t_bcf).real
                            C0_ijkl[:,i,j,k,l] += 2j*reverse_discrete_fourier_transform(self.spectral_density[:,idx_ijkl], self.omega, self.t_bcf).imag


        for i in range(self.nstates):
            for j in range(self.nstates):
                for k in range(self.nstates):
                    for l in range(self.nstates):
                        idx_ij = self.triu_indices_H_flatten.index(np.min([i,j])*self.nstates+np.max([i,j]))
                        idx_kl = self.triu_indices_H_flatten.index(np.min([k,l])*self.nstates+np.max([k,l]))

                        if i != j and k != l:
                            V_tilde_ij = self.transformed_system_Hamiltonian[idx_ij]
                            V_tilde_kl = self.transformed_system_Hamiltonian[idx_kl]
                            kappa_ij = self.kappa[idx_ij]
                            kappa_kl = self.kappa[idx_kl]

                            self.bcf[:,i,j,k,l] = (V_tilde_ij + kappa_ij * I0_ijkl[:,k,l,i,j]) * (V_tilde_kl + kappa_kl * I0_ijkl[:,j,i,k,l]) * np.exp(-L_ijkl[:,i,j,k,l])
                            self.bcf[:,i,j,k,l] += kappa_ij * kappa_kl * C0_ijkl[:,i,j,k,l] * np.exp(-L_ijkl[:,i,j,k,l])
                            self.bcf[:,i,j,k,l] -= V_tilde_ij*V_tilde_kl

                        # check symmetry
                        #err = np.abs(self.bcf[1:,i,j,k,l]-self.bcf[1:][::-1,l,k,j,i].conjugate())
                        #print(i,j,k,l,np.max(err), np.mean(err))
        
        if save:
            np.save(f'{filename:s}.npy', np.column_stack((self.t_bcf, self.bcf.reshape(len(self.t_bcf), self.nstates**4))))

        return self.bcf


def masked_scalar_correlation_function(data1, data2, mask1, mask2):
    # calculate the time correlation function for scalar functions data1 and data2
    # if data1 == data2 this will be the autocorrelation function
    # Due to failed calculations at certain time steps, some points in the data must be discarded
    # mask describes which points should be kept
    assert len(data1) == len(data2)

    mask = mask1 & mask2

    mean1 = np.average(data1[mask])
    fluctuation_raw1 = data1 - mean1
    fluctuation1 = np.where(mask, fluctuation_raw1, 0.0)

    mean2 = np.average(data2[mask])
    fluctuation_raw2 = data2 - mean2
    fluctuation2 = np.where(mask, fluctuation_raw2, 0.0)

    n = len(data1)
    cf = np.zeros(n)
    for t in range(n):
        # Shifted mask: where both the original and shifted points are True
        combined_mask = mask[:n-t] & mask[t:]

        # Count how many valid pairs we actually have at this lag
        count = np.sum(combined_mask)
        
        if count > 0:
            # Sum of products of valid pairs
            product_sum = np.sum(fluctuation1[:n-t] * fluctuation2[t:])
            # Average of products / global mean-square
            cf[t] = (product_sum / count)
        else:
            cf[t] = np.nan  # No valid pairs at this lag

    return cf

def discrete_fourier_transform(signal, t, omega):
    """
    Computes the Discrete Fourier Transform of a 1D signal from time domain to frequency domain.
    C(w) = \int C(t) exp(iwt) dt
    """
    dt = t[-1]-t[-2]

    exponent = 1j * np.outer(omega, t)
    e = np.exp(exponent)

    return np.dot(e, signal)*dt

def reverse_discrete_fourier_transform(spectrum, omega, t):
    """
    Computes the Discrete Fourier Transform of a 1D spectrum from frequency domain to time domain.
    C(t) = 1/2pi * \int C(t) exp(-iwt) dw
    """
    domega = omega[-1]-omega[-2]

    exponent = -1j * np.outer(t, omega)
    e = np.exp(exponent)

    return 1/(2*np.pi) * np.dot(e, spectrum)*domega

def remove_linear_baseline(data, last=20):
    def linear(x,a):
        return a*x
    a = curve_fit(linear, np.arange(len(data))[-last:], data[-last:])[0]
    return data - linear(np.arange(len(data)),a)

def coth(x):
    with np.errstate(divide='ignore', invalid='ignore'):
        cothx = 1/np.tanh(x)
    return cothx

def triu2symmetric(data, n):
    symm = np.zeros((n,n))
    indices = np.triu_indices(n)
    symm[indices] = data

    return symm + symm.T - np.diag(np.diag(symm))

def batch_triu2symmetric(data, n):
    b = data.shape[0]
    mapping = np.zeros((n, n), dtype=int)
    r, c = np.triu_indices(n)
    mapping[r, c] = np.arange(len(r))
    mapping = np.maximum(mapping, mapping.T)
    return data[:, mapping]

class WeightingFunction():
    def __init__(self, omega_c, exponent):
        self.omega_c = omega_c
        self.exponent = exponent

    def __call__(self, omega):
        return 1-np.exp(-(omega/self.omega_c)**self.exponent)

