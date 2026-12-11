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
Bohr2A = 0.529177

gamma = 20/2/np.pi*wn2Ha # in a.u., corresponds to broading of the spectral density by 20 cm^-1
kBT = 6.64e-3/Ha2eV # in a.u., T = 77K

nstates = 9
nvib = 3

#================================
# calculate system Hamiltonian and bcf 
#================================

# we will perform all calculations in atomic units
system_Hamiltonian = np.load('../../Hamiltonian_vib012.npy')/Ha2eV
timesteps = np.load('../../timesteps.npy')/au2ps

weighting_function = WeightingFunction(omega_c=200*wn2Ha, exponent=2)
#weighting_function = lambda x: 0

system = BCFCalculatorLinear(timesteps, system_Hamiltonian, weighting_function, Condon_approx=False)

t, bcf = system.calc_transformed_bath_correlation_function_DFT(kBT, read=True, filename='../../transformed_bath_correlation_function')

system_H = np.load('system_H_sampled_q.npy')
rp_mat = np.load('rp_mat_sampled_q.npy')

L = RedfieldLiouvillian(nstates, system_H, t, bcf, real_hft=False, read_bcf_hft=True, filename='../../bcf_hft_dense_omega')
print('\nAdiabatic energy gap / eV')
print(L.adiabatic_energy_gap*Ha2eV)
print('\nRedfield tensor in Liouville space / a.u.')
print(L.Redfield_Liouville_space)

#np.save('bcf_hft.npy', L.bcf_hft)

# rotation matrix between diabatic and adiabatic basis
C = L.C
#np.save('C_mat.npy', C)

#================================
# run dynamics
#================================

# initial state is LES0
initial_rho_diabatic = np.zeros((nstates,nstates))
initial_rho_diabatic[0,0] = 1
initial_rho_adiabatic = np.matmul(np.matmul(C, initial_rho_diabatic), C.T)
init_rho_ad_Liouville = initial_rho_adiabatic.reshape(nstates*nstates)

dt = 0.2
nsteps = 500000
traj = RK4_propagator(init_rho_ad_Liouville, L, dt=dt, nsteps=nsteps)
traj = traj.reshape((nsteps,nstates,nstates))

t_dyn = dt*np.arange(nsteps)
#np.save('traj.npy', np.column_stack((t_dyn, traj.reshape(nsteps, -1))))


# calculate population and proton position expectation value
pops = np.zeros([len(t_dyn), nstates])
for i,frame in enumerate(traj):
    rho_diabatic = np.matmul(np.matmul(C.T, frame), C)
    pops[i] = np.diag(rho_diabatic).real

rp_dyn = np.zeros(len(t_dyn))
for i,frame in enumerate(traj):
    rho_diabatic = np.matmul(np.matmul(C.T, frame), C)
    rp_dyn[i] = np.sum(np.diag(np.matmul(rho_diabatic, rp_mat))).real 

np.save('pops_dyn.npy', np.column_stack((t_dyn, pops)))
np.save('rp_dyn.npy', np.column_stack((t_dyn, rp_dyn)))

# plot total population and proton position expectation value 
fig = plt.figure(figsize=(6,6))
gs = fig.add_gridspec(2, hspace=0)
ax1,ax2 = gs.subplots(sharex=True, sharey=False)

au2fs = 0.02419
labels = ['LES', 'LEPT', 'CSS']
colors = ['b', 'r', 'darkgreen']
xmax = 2 

for i, (label, color) in enumerate(zip(labels, colors)):
    ax1.plot(t_dyn*au2fs*1e-3, np.sum(pops[:,i*nvib:(i+1)*nvib], axis=1), '-', lw=1.5, label=label, color=color)

ax1.legend(fontsize=18, frameon=False, ncols=1)
ax1.set_xlabel(r'$t$ / ps', fontsize=20)
ax1.set_ylabel('Population', fontsize=20, labelpad=10)
ax1.set_xlim(0,xmax)
ax1.set_ylim(0,1.0)
ax1.tick_params(labelsize=18)

ax2.plot(t_dyn*au2fs*1e-3, rp_dyn*Bohr2A, '-', lw=1.5, color='k')
ax2.plot(t_dyn*au2fs*1e-3, np.zeros(len(t_dyn)), '--', lw=1.5, color='darkgray')

#ax2.legend(fontsize=18, frameon=False, ncols=1)
ax2.set_xlabel(r'$t$ / ps', fontsize=20)
ax2.set_ylabel(r'$\langle r_{\rm p}\rangle \ /\ \rm\AA$', fontsize=18, labelpad=-10)
ax2.set_xlim(0,xmax)
ax2.set_ylim(-0.7,0.7)
ax2.tick_params(labelsize=18)
plt.tight_layout()
plt.savefig('PCET-PCEnT_dynamics.png', dpi=300)
plt.close()

