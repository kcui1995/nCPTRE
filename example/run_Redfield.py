import numpy as np
import matplotlib.pyplot as plt
from nCPTRE.BCFCalculator import BCFCalculatorLinear
from nCPTRE.BCFCalculator import WeightingFunction
from nCPTRE.BCFCalculator import triu2symmetric
from nCPTRE.Redfield import RedfieldLiouvillian
from nCPTRE.integrator import RK4_propagator

eV2Ha = 1/27.2114
Ha2eV = 27.2114
au2ps = 2.418884326e-17*1e12 #covert atomic unit of time to ps
eV2wn = 8065.73
wn2Ha = 1/eV2wn/Ha2eV

gamma = 20/2/np.pi*wn2Ha # in a.u., corresponds to broading of the spectral density by 20 cm^-1
kBT = 6.64e-3/Ha2eV # in a.u., T = 77K

nstates = 3     # total number of states in the system
nvib = 1        # number of proton vibrational states associated with each electronic state
dE_PCEnT = -0.15*eV2Ha
dE_PCET = -0.1*eV2Ha

#=========================================================
# calculate transformed system Hamiltonian and bcf 
#=========================================================

# load the data from file and convert to atomic unit
system_Hamiltonian = np.load('Hamiltonian.npy')/Ha2eV
timesteps = np.load('timesteps.npy')/au2ps

# define the weighting function for partial polaron transformation
# W(omega) = 1-np.exp(-(omega/omega_c)**exponent)
weighting_function = WeightingFunction(omega_c=200*wn2Ha, exponent=2)

system = BCFCalculatorLinear(timesteps, system_Hamiltonian, weighting_function, Condon_approx=False)

# calculate the classical bath correlation function, 
# and perform Foureir transformation to get the spectral density
# a damping function is applied for spectral density calculation
t, cf = system.calc_classical_bath_correlation_function(droplast=250)
freq, spectral_density = system.calc_spectral_density_DFT(kBT=kBT, damping=True, gamma=gamma)
spectral_density = system.cleanup_spectral_density(last=100, lowpass=350)

# Then use these quantities to calculate the transformed system Hamiltonian and quantum bath correlation function
system_H = system.calc_transformed_system_Hamiltonian(kBT=kBT)
bcf = system.calc_transformed_bath_correlation_function_DFT(kBT)

# a different syntax if set read=True
#t, bcf = system.calc_transformed_bath_correlation_function_DFT(kBT, read=True)

# Print the transformed system Hamiltonian and transformed reorganization energy
system_H = triu2symmetric(system_H, system.nstates)
print('System Hamiltonian after partial polaron transformation / eV')
print(system_H*Ha2eV)

lambda_tilde = system.transformed_reorganization_energy
print('\nReorganization energies after partial polaron transformation / eV')
print(lambda_tilde*Ha2eV)


#=========================================================
# shift the energies in the transformed system Hamiltonian 
#=========================================================

E0 = np.diag(system_H) - lambda_tilde
dE_PCEnT0 = E0[nvib]-E0[0]
dE_PCET0 = E0[2*nvib]-E0[0]
E_shift = np.concatenate([np.zeros(nvib), (dE_PCEnT-dE_PCEnT0)*np.ones(nvib), (dE_PCET-dE_PCET0)*np.ones(nvib)])
system_H += np.diag(E_shift)

print('\nSystem Hamiltonian with shifted energies / eV')
print(system_H*Ha2eV)

# save the final systen Hamiltonian for post-analysis
np.save('system_Hamiltonian_shifted.npy', system_H)


#=========================================================
# construct the Redfield tensor for dynamics simulation 
#=========================================================

L = RedfieldLiouvillian(nstates, system_H, t, bcf, real_hft=False)
print('\nAdiabatic energy gap / eV')
print(L.adiabatic_energy_gap*Ha2eV)

# save the rotation matrix between diabatic and adiabatic basis
# and the half Fourier transformation of the quantum bath correlation function
# for post-analysis
C = L.C
np.save('C_mat.npy', C)
np.save('bcf_hft.npy', L.bcf_hft)


#=========================================================
# run dynamics
#=========================================================

# initial state is LES0
initial_rho_diabatic = np.zeros((nstates,nstates))
initial_rho_diabatic[0,0] = 1

# convert the initial density matrix to adiabatic basis and then to Liouville space
initial_rho_adiabatic = np.matmul(np.matmul(C, initial_rho_diabatic), C.T)
init_rho_ad_Liouville = initial_rho_adiabatic.reshape(nstates*nstates)

dt = 0.5    # in a.u.
nsteps = 80000
traj = RK4_propagator(init_rho_ad_Liouville, L, dt=dt, nsteps=nsteps)
traj = traj.reshape((nsteps,nstates,nstates))

# save the trajectory
t_dyn = dt*np.arange(nsteps)
np.save('traj.npy', np.column_stack((t_dyn, traj.reshape(nsteps, -1))))


#=========================================================
# plot the time-dependent population
#=========================================================
pops = np.zeros([nsteps, nstates])
for i,frame in enumerate(traj):
    rho_diabatic = np.matmul(np.matmul(C.T, frame), C)
    pops[i] = np.diag(rho_diabatic).real

au2fs = 0.02419
labels = ['LES', 'LEPT', 'CSS']
colors = ['b', 'r', 'darkgreen']
for i in range(nstates): 
    if i%nvib == 0:
        plt.plot(np.arange(nsteps)*dt*au2fs, pops[:,i], '-', lw=1.5, label=f'{labels[i//nvib]:s}', color=colors[i//nvib], alpha=1-0.4*(i%nvib))
    else:
        plt.plot(np.arange(nsteps)*dt*au2fs, pops[:,i], '-', lw=1.5, color=colors[i//nvib], alpha=1-0.4*(i%nvib))

plt.legend(fontsize=18, frameon=False, ncols=1)
plt.xlabel(r'$t$ / fs', fontsize=18)
plt.ylabel('Population', fontsize=18)
plt.xlim(0,nsteps*dt*au2fs)
plt.ylim(0,1.0)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.tight_layout()
plt.savefig('Redfield_dynamics.png', dpi=300)
plt.close()
