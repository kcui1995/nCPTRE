import numpy as np
import matplotlib.pyplot as plt
from nCPTRE.expectation import ExpectationValuePrep 
from nCPTRE.BCFCalculator import WeightingFunction
from nCPTRE.BCFCalculator import triu2symmetric
from scipy.optimize import curve_fit

eV2Ha = 1/27.2114
Ha2eV = 27.2114
au2ps = 2.418884326e-17*1e12 #covert atomic unit of time to ps
eV2wn = 8065.73
Bohr2A = 0.529177
wn2Ha = 1/eV2wn/Ha2eV

gamma = 20/2/np.pi*wn2Ha # in a.u., corresponds to broading of the spectral density by 20 cm^-1
kBT = 6.64e-3/Ha2eV # in a.u., T = 77K

nstates = 9
nvib = 3

t_dyn = np.load('00/00/pops_dyn.npy')[:,0]

ave_pops_dyn = np.zeros((len(t_dyn), nstates))
ave_rp_dyn = np.zeros(len(t_dyn))

def linear(x, a, b):
    return a*x+b

bad_data_cnt = 0
pop_thresh = 1.1
for ii in range(50):
    for jj in range(100): 
        pops_dyn_tmp = np.load(f'{ii:02d}/{jj:02d}/pops_dyn.npy')[:,1:]
        rp_dyn_tmp = np.load(f'{ii:02d}/{jj:02d}/rp_dyn.npy')[:,1]

        max_pop = np.max(pops_dyn_tmp, axis=None)
        min_pop = np.min(pops_dyn_tmp, axis=None)

        # exclude unstable trajectories from the average
        # a simulation is unstable is the slope for proton dynamics is negative
        # or the population exceed the [0,1] range
        a, b = curve_fit(linear, t_dyn[::10], rp_dyn_tmp[::10])[0]
        if a < 0 or max_pop > pop_thresh or min_pop < 1-pop_thresh:
            #print(ii, jj, a)
            bad_data_cnt += 1
        else:
            ave_pops_dyn += pops_dyn_tmp
            ave_rp_dyn += rp_dyn_tmp

print(bad_data_cnt)
ave_pops_dyn /= (5000-bad_data_cnt)
ave_rp_dyn /= (5000-bad_data_cnt)


# plot total population and proton position expectation value 
# plot population for each vibronic state

au2fs = 0.02419
labels = ['LES', 'LEPT', 'CSS']
colors = ['b', 'r', 'darkgreen']
lss = ['-', '--', '-.']
xmax = 600

fig = plt.figure(figsize=(5,9))
gs = fig.add_gridspec(3, hspace=0)
ax1,ax2,ax3 = gs.subplots(sharex=True, sharey=False)

for i, (label, color) in enumerate(zip(labels, colors)):
    ax1.plot(t_dyn*au2fs, np.sum(ave_pops_dyn[:,i*nvib:(i+1)*nvib], axis=1), '-', lw=1.5, label=label, color=color)

ax1.legend(fontsize=15, frameon=False, ncols=1, loc=7)
ax1.set_xlabel(r'$t$ / fs', fontsize=18)
ax1.set_ylabel('Population', fontsize=18, labelpad=10)
ax1.set_xlim(0,xmax)
ax1.set_ylim(0,1.0)
ax1.tick_params(labelsize=16)

ax2.plot(t_dyn*au2fs, ave_rp_dyn*Bohr2A, '-', lw=1.5, color='k')
ax2.plot(t_dyn*au2fs, np.zeros(len(t_dyn)), '--', lw=1.5, color='darkgray')

#ax2.legend(fontsize=18, frameon=False, ncols=1)
ax2.set_xlabel(r'$t$ / fs', fontsize=18)
ax2.set_ylabel(r'$\langle r_{\rm p}\rangle \ /\ \rm\AA$', fontsize=18, labelpad=-10)
ax2.set_xlim(0,xmax)
ax2.set_ylim(-0.7,0.7)
ax2.tick_params(labelsize=16)
for i in range(nstates):
    plt.plot(t_dyn*au2fs, ave_pops_dyn[:,i], lss[i%nvib], lw=1.5, color=colors[i//nvib], alpha=1-0.15*(i%nvib))
    if i//nvib == 0:
        plt.plot([0,1], [-1,-1], lss[i%nvib], color='k', lw=1.5, label=r'$\nu$'+f' = {i%nvib:d}')

ax3.legend(fontsize=15, frameon=False, ncols=1)
ax3.set_xlabel(r'$t$ / fs', fontsize=18)
ax3.set_ylabel('Population', fontsize=18, labelpad=10)
ax3.set_xlim(0,xmax)
ax3.set_ylim(0,1.0)
ax3.tick_params(labelsize=16)

plt.tight_layout()
plt.savefig('PCET-PCEnT_dynamics.png', dpi=300)
plt.close()
