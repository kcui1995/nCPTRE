import numpy as np
import matplotlib.pyplot as plt
from nCPTRE.Redfield import calc_population_flux

nstates = 3     # total number of states in the system
nvib = 1        # number of proton vibrational states associated with each electronic state

# load the data
bcf_hft = np.load('bcf_hft.npy')
C = np.load('C_mat.npy')
data_tmp = np.load('traj.npy')
t_dyn = data_tmp[:,0].real
traj = data_tmp[:,1:].reshape((len(t_dyn),nstates,nstates))
system_H = np.load('system_Hamiltonian_shifted.npy')
ntimesteps = len(t_dyn)

# we are interested in the population flux between pairs of electronic states
mask_LES = np.zeros(nstates, dtype=bool)
mask_LEPT = np.zeros(nstates, dtype=bool)
mask_CSS = np.zeros(nstates, dtype=bool)
mask_LES[0:nvib] = True
mask_LEPT[nvib:2*nvib] = True
mask_CSS[2*nvib:3*nvib] = True

def calc_electronic_population_flux(vibronic_population_flux, masks):
    n_elec = len(masks)
    nstates = vibronic_population_flux.shape[-1]
    electronic_population_flux = np.zeros((vibronic_population_flux.shape[0], n_elec, n_elec))

    mask_2d = np.zeros((n_elec, n_elec, nstates, nstates), dtype=bool)
    for i in range(n_elec):
        for j in range(n_elec):
            mask_2d[i,j] = np.outer(masks[i], masks[j])

    for t in range(len(vibronic_population_flux)):
        for i in range(n_elec):
            for j in range(n_elec):
                electronic_population_flux[t,i,j] = np.sum(vibronic_population_flux[t][mask_2d[i,j]])
    
    # in electronic_population_flux[i,j] 
    # the first index is the final state the second index is the initial state

    return electronic_population_flux

vibronic_population_flux = calc_population_flux(nstates, traj, C, system_H, bcf_hft)
electronic_population_flux = calc_electronic_population_flux(vibronic_population_flux, [mask_LES, mask_LEPT, mask_CSS])

LES2LEPT_flux = electronic_population_flux[:,1,0]
LES2CSS_flux = electronic_population_flux[:,2,0]
CSS2LEPT_flux = electronic_population_flux[:,1,2]

au2fs = 0.02419

plt.plot(t_dyn*au2fs, LES2LEPT_flux/au2fs, '-', lw=2, label=r'LES$\rightarrow$LEPT')
plt.plot(t_dyn*au2fs, LES2CSS_flux/au2fs, '-', lw=2, label=r'LES$\rightarrow$CSS')
plt.plot(t_dyn*au2fs, CSS2LEPT_flux/au2fs, '-', lw=2, label=r'CSS$\rightarrow$LEPT')
plt.legend()
plt.xlabel(r'$t$ / fs', fontsize=18)
plt.ylabel(r'Population flux / fs$^{-1}$', fontsize=18)
plt.xlim(0, t_dyn[-1]*au2fs)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.tight_layout()
plt.savefig('population_flux.png', dpi=300)
plt.clf()


# calculate time integral of the flux
dt = t_dyn[1] - t_dyn[0]
P_LES2LEPT = np.cumsum(LES2LEPT_flux)*dt
P_LES2CSS = np.cumsum(LES2CSS_flux)*dt
P_CSS2LEPT = np.cumsum(CSS2LEPT_flux)*dt

# calculate the population of electronic states
pops = np.zeros([len(t_dyn), nstates])
for i,frame in enumerate(traj):
    rho_diabatic = np.matmul(np.matmul(C.T, frame), C)
    pops[i] = np.diag(rho_diabatic).real
LES_pop = np.sum(pops[:,0:nvib], axis=1)
LEPT_pop = np.sum(pops[:,nvib:2*nvib], axis=1)
CSS_pop = np.sum(pops[:,2*nvib:3*nvib], axis=1)

plt.plot(t_dyn*au2fs, P_LES2LEPT, '-', lw=2, label=r'LES$\rightarrow$LEPT')
plt.plot(t_dyn*au2fs, P_CSS2LEPT, '-', lw=2, label=r'CSS$\rightarrow$LEPT')
plt.legend(fontsize=16, frameon=False)
plt.xlabel(r'$t$ / fs', fontsize=18)
plt.ylabel(r'Decomposed $P_{\rm LEPT}$',  fontsize=18)
plt.xlim(0, t_dyn[-1]*au2fs)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.tight_layout()
plt.savefig('LEPT_pop_decompose.png', dpi=300)
plt.clf()
