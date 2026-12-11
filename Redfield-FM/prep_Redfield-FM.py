import numpy as np
import matplotlib.pyplot as plt
from nCPTRE.BCFCalculator import BCFCalculatorLinear
from nCPTRE.BCFCalculator import WeightingFunction, discrete_fourier_transform
from nCPTRE.BCFCalculator import triu2symmetric
from nCPTRE.Redfield import RedfieldLiouvillian
from nCPTRE.expectation import ExpectationValuePrep 
try:
    from scipy.integrate import simps
except ImportError:
    from scipy.integrate import simpson as simps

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
dE_PCEnT = -0.15*eV2Ha
dE_PCET = -0.2*eV2Ha

#================================
# calculate system Hamiltonian and bcf 
#================================

# we will perform all calculations in atomic units
system_Hamiltonian = np.load('Hamiltonian_vib012.npy')/Ha2eV
timesteps = np.load('timesteps.npy')/au2ps

weighting_function = WeightingFunction(omega_c=200*wn2Ha, exponent=2)

system = BCFCalculatorLinear(timesteps, system_Hamiltonian, weighting_function, Condon_approx=False)

t, cf = system.calc_classical_bath_correlation_function(droplast=250, read=True)
freq, spectral_density = system.calc_spectral_density_DFT(kBT=kBT, damping=True, gamma=gamma, read=True)
spectral_density = system.cleanup_spectral_density(last=100, lowpass=350)

# Modify the spectral density: separate it into the contribution of frozen and non-frozen modes
def S(omega, omega_FM):
    return (1-(omega/omega_FM)**2)**2 * np.heaviside(omega_FM-omega,0)

spectral_density_frozen = S(freq, omega_FM=200*wn2Ha)[:,None]*spectral_density 
spectral_density_nonfrozen = (1-S(freq, omega_FM=200*wn2Ha))[:,None]*spectral_density 

# replace the total spectral density by the spectral density for non-frozen modes in subsequent calculations
system.spectral_density = spectral_density_nonfrozen

np.save('spectral_density_frozen.npy', spectral_density_frozen)
np.save('spectral_density_nonfrozen.npy', spectral_density_nonfrozen)

"""
for idx_ijkl in range(system.spectral_density.shape[-1]):
    idx_ij = system.triu_indices_J_flatten[idx_ijkl]//system.n_unique_elements
    idx_kl = system.triu_indices_J_flatten[idx_ijkl]%system.n_unique_elements

    if idx_ij == idx_kl:
        plt.plot(freq/wn2Ha, spectral_density_frozen[:,idx_ijkl])
        plt.xlim(0,500)
        plt.show()
"""

system_H = system.calc_transformed_system_Hamiltonian(kBT=kBT, save=False)
system_H = triu2symmetric(system_H, system.nstates)
print('System Hamiltonian after partial polaron transformation / eV')
print(system_H*Ha2eV)

np.save('kappa.npy', system.kappa)
np.save('Lambda.npy', system.Lambda)

lambda_tilde = system.transformed_reorganization_energy
print('\nReorganization energies of the non-frozen modes after partial polaron transformation / eV')
print(lambda_tilde*Ha2eV)

bcf = system.calc_transformed_bath_correlation_function_DFT(kBT, read=False)
#t, bcf = system.calc_transformed_bath_correlation_function_DFT(kBT, read=True)


#================================
# modify the energies in system Hamiltonian 
#================================

# lambda_tilde is the renormalized reorganization energy for the non-frozen mode
# still need to calculate the reorg energy for the frozen mode to fully determine reaction energies

reorganization_energy_frozen = np.zeros(system.nstates)
for i in range(system.nstates):
    idx_tmp = system.triu_indices_H_flatten.index(i*system.nstates+i)
    idx = system.triu_indices_J_flatten.index(idx_tmp*system.n_unique_elements+idx_tmp)

    with np.errstate(divide='ignore', invalid='ignore'):
        integrand = spectral_density_frozen[:,idx]/freq
    integrand[freq==0] = 0 

    reorganization_energy_frozen[i] = simps(integrand, freq)/np.pi

print('\nReorganization energies of the frozen modes / eV')
print(reorganization_energy_frozen*Ha2eV)

E0 = np.diag(system_H) - lambda_tilde - reorganization_energy_frozen
dE_PCEnT0 = E0[nvib]-E0[0]
dE_PCET0 = E0[2*nvib]-E0[0]
E_shift = np.concatenate([np.zeros(nvib), (dE_PCEnT-dE_PCEnT0)*np.ones(nvib), (dE_PCET-dE_PCET0)*np.ones(nvib)])
system_H += np.diag(E_shift)

print('\nSystem Hamiltonian with shifted energies / eV')
print(system_H*Ha2eV)

np.save('system_Hamiltonian_shifted_qfrozen0.npy', system_H)

L = RedfieldLiouvillian(nstates, system_H, t, bcf, real_hft=False, save_bcf_hft=True)


#================================
# calculate bath averanged rp in the polaron frame 
#================================

proton_position = np.load('proton_pos_mat_vib012.npy')/Bohr2A

system_rp = ExpectationValuePrep(timesteps, system_Hamiltonian, proton_position, weighting_function, observable_name='rp')

t, cf = system_rp.calc_classical_bath_correlation_function(droplast=250, read=True)
freq, spectral_density = system_rp.calc_spectral_density_DFT(kBT=kBT, damping=True, gamma=gamma, read=True)
spectral_density = system_rp.cleanup_spectral_density(last=100, lowpass=350)

spectral_density_frozen = S(freq, omega_FM=200*wn2Ha)[:,None]*spectral_density 
spectral_density_nonfrozen = (1-S(freq, omega_FM=200*wn2Ha))[:,None]*spectral_density 
system_rp.spectral_density = spectral_density_nonfrozen

t_obs_cf, obs_cf = system_rp.calc_observable_correlation_function(droplast=250, read=True)
freq_obs_J, obs_spectral_density = system_rp.calc_observable_spectral_density_DFT(kBT=kBT, damping=True, gamma=gamma, read=True)
obs_spectral_density = system_rp.cleanup_observable_spectral_density(last=100, lowpass=350)

obs_spectral_density_frozen = S(freq, omega_FM=200*wn2Ha)[:,None]*obs_spectral_density 
obs_spectral_density_nonfrozen = (1-S(freq, omega_FM=200*wn2Ha))[:,None]*obs_spectral_density 
system_rp.obs_spectral_density = obs_spectral_density_nonfrozen

np.save('rp_spectral_density_frozen.npy', obs_spectral_density_frozen)
#np.save('rp_spectral_density_nonfrozen.npy', obs_spectral_density_nonfrozen)

rp_mat = system_rp.calc_zeroth_order_bath_averaged_observable(kBT=kBT, filename='zeroth_order_bath_averaged_rp_qfrozen0')
rp_mat = triu2symmetric(rp_mat, system.nstates)
print('\nBath averaged rp matrix in the proton frame / A')
print(rp_mat*Bohr2A)

np.save('rp_Lambda.npy', system_rp.obs_Lambda)
