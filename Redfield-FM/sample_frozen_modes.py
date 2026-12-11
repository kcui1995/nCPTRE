import numpy as np
import matplotlib.pyplot as plt
from nCPTRE.BCFCalculator import BCFCalculatorLinear
from nCPTRE.BCFCalculator import WeightingFunction, batch_triu2symmetric, triu2symmetric
from scipy.optimize import curve_fit, minimize, nnls
from scipy.signal import find_peaks
from scipy.interpolate import interp1d
import os

eV2Ha = 1/27.2114
Ha2eV = 27.2114
au2ps = 2.418884326e-17*1e12 #covert atomic unit of time to ps
eV2wn = 8065.73
wn2Ha = 1/eV2wn/Ha2eV
Bohr2A = 0.529177

gamma = 20/2/np.pi*wn2Ha # in a.u., corresponds to broading of the spectral density by 20 cm^-1
kBT = 6.64e-3/Ha2eV # in a.u., T = 77K

nstates = 9
nvib = 3


def get_diagonal_spectral_density_frozen(system, spectral_density_frozen):
    # get J_mnmn for spectral density
    diagonal_spectral_density_frozen = np.zeros([spectral_density_frozen.shape[0], system.n_unique_elements])

    for idx_ijkl in range(spectral_density_frozen.shape[-1]):
        idx_ij = system.triu_indices_J_flatten[idx_ijkl]//system.n_unique_elements
        idx_kl = system.triu_indices_J_flatten[idx_ijkl]%system.n_unique_elements

        if idx_ij == idx_kl:
            diagonal_spectral_density_frozen[:, idx_ij] = spectral_density_frozen[:,idx_ijkl]
    
    return diagonal_spectral_density_frozen
  
        
def get_rp_mnkk_spectral_density_frozen(system, rp_spectral_density_frozen):
    # get J^p_mnkk for rp cross spectral density
    rp_mnkk_spectral_density_frozen = np.zeros([rp_spectral_density_frozen.shape[0], system.nstates, system.n_unique_elements])

    for idx_ij in range(system.n_unique_elements):
        for k in range(system.nstates):
            idx_kk = system.triu_indices_H_flatten.index(k*system.nstates+k)
            idx_ijkk = idx_ij*system.n_unique_elements+idx_kk
            rp_mnkk_spectral_density_frozen[:, k, idx_ij] = rp_spectral_density_frozen[:,idx_ijkk]

    # since J^p_mnkk \propto dr_mn \gamma_kk and \gamma_kk can have different signs for each k
    # we will align the sign and then average over k
    signs = np.zeros([nstates, system.n_unique_elements])
    for idx_ij in range(system.n_unique_elements):
        if not np.all(rp_mnkk_spectral_density_frozen[:,:,idx_ij] == 0):
            ref = rp_mnkk_spectral_density_frozen[:,0,idx_ij]
            inner_prod = ref @ rp_mnkk_spectral_density_frozen[:,:,idx_ij]
            signs[:,idx_ij] = np.where(inner_prod >= 0, 1.0, -1.0)
        
    signs = np.sign(np.average(signs, axis=1))
    #print(signs) 

    #for ij in range(system.n_unique_elements):
    #    plt.plot(freq/wn2Ha, rp_mnkk_spectral_density_frozen[:,:,ij]*signs[None,:])
    #    plt.xlim(0,300)
    #    plt.show()

    return signs, rp_mnkk_spectral_density_frozen


def get_discretized_frequencies(freq, diagonal_spectral_density_frozen):
    """
    find peak position for each spectral density
    """
    all_peaks = set([]) 
    for i in range(diagonal_spectral_density_frozen.shape[-1]):
        peaks = find_peaks(diagonal_spectral_density_frozen[:,i])

        dy = np.gradient(diagonal_spectral_density_frozen[:,i] , freq)
        d2y = np.gradient(dy, freq)
        # Find extrema in the first derivative
        shoulders = find_peaks(np.abs(dy),)

        centers = np.concatenate([peaks[0], shoulders[0]])

        all_peaks = all_peaks.union(set(centers))

    all_peaks = np.array(list(all_peaks))
    all_peaks.sort()
    omega_alpha = freq[all_peaks]

    return omega_alpha


def single_lorentzian(omega, height, center, width):
    return height*(1.0 / np.pi) * width / ((omega - center)**2 + width**2)


class multi_lorentzian():
    def __init__(self, centers, widths):
        assert len(widths) == 1 or len(widths) == len(centers)
        if len(widths) == 1:
            self.widths = np.ones(len(centers))*widths
        else:
            self.widths = widths
        self.centers = centers
        self.npeaks = len(centers)
        
    def multi_lorentzian_fixed_width(self, omega, *heights):
        signal = 0
        for i in range(self.npeaks):
            signal += single_lorentzian(omega, heights[i], self.centers[i], self.widths[i])
        
        return signal

    def __call__(self, omega, *heights):
        return self.multi_lorentzian_fixed_width(omega, *heights)


class multi_lorentzian_flexible_width(multi_lorentzian):
    def __init__(self, centers):
        super().__init__(centers, widths=0)

    def multi_lorentzian_flexible_width(self, omega, heights, widths):
            signal = 0
            for i in range(self.npeaks):
                signal += single_lorentzian(omega, heights[i], self.centers[i], widths[i])
            
            return signal

    def __call__(self, omega, heights, widths):
        return self.multi_lorentzian_flexible_width(omega, heights, widths)


def get_coupling_matrix(omega_alpha, freq, diagonal_spectral_density_frozen, thresh=1e-20):
    # fit each spectral density 
    discretized_spectral_density_func = multi_lorentzian(omega_alpha, [gamma])
            
    coupling_matrix = np.zeros([len(omega_alpha), diagonal_spectral_density_frozen.shape[-1]])

    # fit spectral_density_frozen
    for i in range(diagonal_spectral_density_frozen.shape[-1]):
        if not np.all(diagonal_spectral_density_frozen[:,i] == 0):
            max_height = np.max(diagonal_spectral_density_frozen[:,i])
            heights = curve_fit(discretized_spectral_density_func, freq, diagonal_spectral_density_frozen[:,i]/max_height, p0=np.zeros(len(omega_alpha)), bounds=(0, np.inf), 
                                xtol=1e-14, ftol=1e-14, gtol=1e-14)[0] * max_height

            heights = np.where(heights < thresh, 0, heights)
            coupling_matrix[:,i] = np.sqrt(heights/np.pi)
        else:
            heights = np.zeros(len(omega_alpha))

        #print(heights)
        #plt.plot(freq/wn2Ha, diagonal_spectral_density_frozen[:,i])
        #plt.plot(freq/wn2Ha, discretized_spectral_density_func(freq, *heights))
        #plt.xlim(0,300)
        #plt.show()
    
    return coupling_matrix

    
def get_rp_coupling_matrix(system, omega_alpha, freq, rp_mnkk_spectral_density_frozen, gamma_mm_signs, coupling_matrix):
    # fit rp_spectral_density_frozen
    discretized_spectral_density_func = multi_lorentzian(omega_alpha, [gamma])
    rp_coupling_matrix = np.zeros([len(omega_alpha), diagonal_spectral_density_frozen.shape[-1]])
    
    for idx_ij in range(rp_mnkk_spectral_density_frozen.shape[-1]):
        for k in range(system.nstates):
            idx_kk = system.triu_indices_H_flatten.index(k*system.nstates+k)
            if not np.all(rp_mnkk_spectral_density_frozen[:,k,idx_ij] == 0):
                heights_k = curve_fit(discretized_spectral_density_func, freq, rp_mnkk_spectral_density_frozen[:,k,idx_ij], p0=np.zeros(len(omega_alpha)),  
                                    xtol=1e-14, ftol=1e-14, gtol=1e-14)[0]

                #print(heights_k)
                rp_coupling_matrix[:,idx_ij] += np.where(coupling_matrix[:,idx_kk]==0, 0, heights_k/np.pi/coupling_matrix[:,idx_kk]*gamma_mm_signs[k])
            else:
                heights_k = np.zeros(len(omega_alpha))
        
        rp_coupling_matrix[:,idx_ij] /= system.nstates
        #print(rp_coupling_matrix[:,idx_ij])

        #plt.plot(freq/wn2Ha, rp_mnkk_spectral_density_frozen[:,i])
        #plt.plot(freq/wn2Ha, discretized_spectral_density_func(freq, *heights))
        #plt.xlim(0,300)
        #plt.show()
    
    return rp_coupling_matrix


freq = np.load("spectral_density_clean.npy")[:,0]
spectral_density_frozen = np.load("spectral_density_frozen.npy")
rp_spectral_density_frozen = np.load("rp_spectral_density_frozen.npy")

system_Hamiltonian = np.load('Hamiltonian_vib012.npy')/Ha2eV
timesteps = np.load('timesteps.npy')/au2ps
weighting_function = WeightingFunction(omega_c=200*wn2Ha, exponent=2)
system = BCFCalculatorLinear(timesteps, system_Hamiltonian, weighting_function, Condon_approx=False)


diagonal_spectral_density_frozen = get_diagonal_spectral_density_frozen(system, spectral_density_frozen)
gamma_mm_signs, rp_mnkk_spectral_density_frozen = get_rp_mnkk_spectral_density_frozen(system, rp_spectral_density_frozen)

omega_alpha = get_discretized_frequencies(freq, diagonal_spectral_density_frozen)
print(omega_alpha/wn2Ha)

coupling_matrix = get_coupling_matrix(omega_alpha, freq, diagonal_spectral_density_frozen)
rp_coupling_matrix = get_rp_coupling_matrix(system, omega_alpha, freq, rp_mnkk_spectral_density_frozen, gamma_mm_signs, coupling_matrix)

coupling_matrix = batch_triu2symmetric(coupling_matrix, system.nstates)
rp_coupling_matrix = batch_triu2symmetric(rp_coupling_matrix, system.nstates)

np.save('discretized_frozen_mode_freq.npy', omega_alpha)
np.save('discretized_frozen_mode_coupling_matrix.npy', coupling_matrix)
np.save('discretized_frozen_mode_rp_coupling_matrix.npy', rp_coupling_matrix)


def Wigner_stddev(freq, kBT):
    return np.sqrt( 1/(np.tanh(freq/kBT/2)*2*freq) )

print(Wigner_stddev(omega_alpha, kBT))


system_H_q0 = np.load("system_Hamiltonian_shifted_qfrozen0.npy")
rp_mat_q0 = np.load("zeroth_order_bath_averaged_rp_qfrozen0.npy")
kappa = np.load("kappa.npy")
Lambda = np.load("Lambda.npy")
rp_Lambda = np.load("rp_Lambda.npy")

# create 50 folders, each of them contains 100 trajs
# this is just for organizing the files

# although the 7cm-1 peak is needed to fit some spectral densities, this is not a physical frequency for the triad
# when generating samples, ignore this peak

for ii in range(50):
    #os.mkdir(f'{ii:02d}')
    for jj in range(100): 
        #os.mkdir(f'{ii:02d}/{jj:02d}')

        sample_q = np.random.normal(loc=np.zeros(len(omega_alpha)-1), scale=Wigner_stddev(omega_alpha[1:], kBT))
        shift_system_H = -np.sum((sample_q*np.sqrt(2*omega_alpha[1:]))[:,None,None]*coupling_matrix[1:], axis=0) * triu2symmetric(kappa, system.nstates)  * triu2symmetric(Lambda, system.nstates)
        shift_rp_mat = -np.sum((sample_q*np.sqrt(2*omega_alpha[1:]))[:,None,None]*rp_coupling_matrix[1:], axis=0) * triu2symmetric(kappa, system.nstates)  * triu2symmetric(rp_Lambda, system.nstates)

        #print(shift_rp_mat)
        np.save(f'{ii:02d}/{jj:02d}/system_H_sampled_q', system_H_q0+shift_system_H)
        np.save(f'{ii:02d}/{jj:02d}/rp_mat_sampled_q', triu2symmetric(rp_mat_q0, system.nstates)+shift_rp_mat)
