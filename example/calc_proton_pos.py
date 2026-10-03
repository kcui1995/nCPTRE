import numpy as np
import matplotlib.pyplot as plt
from nCPTRE.expectation import ExpectationValuePrep 
from nCPTRE.BCFCalculator import WeightingFunction
from nCPTRE.BCFCalculator import triu2symmetric

eV2Ha = 1/27.2114
Ha2eV = 27.2114
au2ps = 2.418884326e-17*1e12 #covert atomic unit of time to ps
eV2wn = 8065.73
Bohr2A = 0.529177
wn2Ha = 1/eV2wn/Ha2eV

gamma = 20/2/np.pi*wn2Ha # in a.u., corresponds to broading of the spectral density by 20 cm^-1
kBT = 6.64e-3/Ha2eV # in a.u., T = 77K

nstates = 3     # total number of states in the system
nvib = 1        # number of proton vibrational states associated with each electronic state

#=========================================================
# calculate bath averanged rp in the polaron frame 
#=========================================================

# load the data from file and convert to atomic unit
system_Hamiltonian = np.load('Hamiltonian.npy')/Ha2eV
proton_position = np.load('proton_pos_mat.npy')/Bohr2A
timesteps = np.load('timesteps.npy')/au2ps

# define the weighting function
# must be the same as the one used in dynamics simulation
weighting_function = WeightingFunction(omega_c=200*wn2Ha, exponent=2)

system = ExpectationValuePrep(timesteps, system_Hamiltonian, proton_position, weighting_function, observable_name='rp')

# observable calculation also needs the spectral density
# since it has already been calculated during the dynamics, read it from file
freq, spectral_density = system.calc_spectral_density_DFT(read=True, filename='spectral_density_clean')

# calculate the "spectral density" for the observable
t_obs_cf, obs_cf = system.calc_observable_correlation_function(droplast=250, read=False)
freq_obs_J, obs_spectral_density = system.calc_observable_spectral_density_DFT(kBT=kBT, damping=True, gamma=gamma, save=True)
obs_spectral_density = system.cleanup_observable_spectral_density(last=100, lowpass=350)

rp_mat = system.calc_zeroth_order_bath_averaged_observable(kBT=kBT)
rp_mat = triu2symmetric(rp_mat, system.nstates)
print('Bath averaged rp matrix in the proton frame / A')
print(rp_mat*Bohr2A)


#=========================================================
# calculate the time-dependent observable expectation value 
#=========================================================

data_tmp = np.load('traj.npy')
t_dyn = data_tmp[:,0].real
traj = data_tmp[:,1:].reshape((len(t_dyn),nstates,nstates))
C = np.load('C_mat.npy')

# plot proton position expectation value 
rp_dyn = np.zeros(len(t_dyn))
for i,frame in enumerate(traj):
    rho_diabatic = np.matmul(np.matmul(C.T, frame), C)
    rp_dyn[i] = np.sum(np.diag(np.matmul(rho_diabatic, rp_mat))).real 

au2fs = 0.02419
plt.plot(t_dyn*au2fs, rp_dyn*Bohr2A, '-', lw=1.5, color='k')
plt.plot(t_dyn*au2fs, np.zeros(len(t_dyn)), '--', lw=1.5, color='darkgray')

plt.xlabel(r'$t$ / fs', fontsize=18)
plt.ylabel(r'$\langle r_{\rm p}\rangle \ /\ \rm\AA$', fontsize=18)
plt.xlim(0,t_dyn[-1]*au2fs)
plt.ylim(-0.7,0.7)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.tight_layout()
plt.savefig('proton_dynamics.png', dpi=300)
plt.close()
