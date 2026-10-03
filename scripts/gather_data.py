import numpy as np
from ase.io import read, write
from scipy.integrate import simpson as simps

def match_phase(array, ref=0):
    # the data in the 2D array can have an arbitrary +- sign
    # ref is the reference for phase matching, default is the first element in array
    dim = len(array.shape)
    assert dim == 2
    sign_data = np.sign(array[np.arange(len(array)),np.argmax(np.abs(array),axis=1)])
    sign_ref = sign_data[ref]
    relative_sign = sign_data/sign_ref

    return relative_sign


nframe = 5000
nvib = 5
nstates = 3*nvib
n_proton_grid = 20
FGH_ngrid = 512
rp = np.linspace(-1.2,1.2,FGH_ngrid)

dt = 2*0.484*1e-3    # in ps 
t = np.arange(nframe)*dt
np.save('timesteps.npy', t)

#====================================================================
# read data from files
#====================================================================
excitation_energies = np.zeros([nframe, nstates]) # in the order LES, LEPT, CSS
electronic_couplings = np.zeros([nframe, 3])  # in the order LES-LEPT, LES-CSS, LEPT-CSS
transition_dipoles = np.zeros([nframe, 3, 3]) # in the order LES, LEPT, CSS
LES_proton_wfcs = np.zeros([nframe, nvib, FGH_ngrid])
LEPT_proton_wfcs = np.zeros([nframe, nvib, FGH_ngrid])
CSS_proton_wfcs = np.zeros([nframe, nvib, FGH_ngrid])

cnt = 0
for ii in range(20):
    for jj in range(250):
        try:
            Evib_GS, Evib_LES, Evib_LEPT, Evib_CSS = np.loadtxt(f'{250*(ii+1):04d}fs/{jj:03d}/vibronic_energies.dat', unpack=True)
            E0 = Evib_GS[0]
            excitation_energies[ii*250+jj, :nvib] = Evib_LES[:nvib].T - E0
            excitation_energies[ii*250+jj, nvib:2*nvib] = Evib_LEPT[:nvib].T - E0
            excitation_energies[ii*250+jj, 2*nvib:] = Evib_CSS[:nvib].T - E0

            transition_dipoles[ii*250+jj,:,:] = np.load(f'{250*(ii+1):04d}fs/{jj:03d}/transition_dipoles_rp0.npy')

            with open(f'{250*(ii+1):04d}fs/{jj:03d}/electronic_couplings_rp0.dat') as infp:
                lines = infp.readlines()
                for line in lines:
                    if 'LES-LEPT' in line:
                        electronic_couplings[ii*250+jj, 0] = float(line.split()[-1])
                    elif 'LES-CSS' in line:
                        electronic_couplings[ii*250+jj, 1] = float(line.split()[-1])
                    elif 'LEPT-CSS' in line:
                        electronic_couplings[ii*250+jj, 2] = float(line.split()[-1])

            LES_proton_wfcs[ii*250+jj] = np.load(f'{250*(ii+1):04d}fs/{jj:03d}/LES_proton_wfcs.npy')[:nvib]
            LEPT_proton_wfcs[ii*250+jj] = np.load(f'{250*(ii+1):04d}fs/{jj:03d}/LEPT_proton_wfcs.npy')[:nvib]
            CSS_proton_wfcs[ii*250+jj] = np.load(f'{250*(ii+1):04d}fs/{jj:03d}/CSS_proton_wfcs.npy')[:nvib]
        except:
            cnt += 1
        #print(excitation_energies[ii*250+jj])
        #print(electronic_couplings[ii*250+jj])
print(cnt)

#====================================================================
# match the phase for electronic states
#====================================================================
mu_LES = transition_dipoles[:,0,:]
mu_LEPT = transition_dipoles[:,1,:]
mu_CSS = transition_dipoles[:,2,:]
relative_sign_LES = match_phase(mu_LES)
relative_sign_LEPT = match_phase(mu_LEPT)
relative_sign_CSS = match_phase(mu_CSS)
electronic_couplings[:,0] *= (relative_sign_LES*relative_sign_LEPT)
electronic_couplings[:,1] *= (relative_sign_LES*relative_sign_CSS)
electronic_couplings[:,2] *= (relative_sign_LEPT*relative_sign_CSS)

#====================================================================
# calculate mean electronic coupling
#====================================================================
mean_electronic_coupling = np.zeros(3)
mask_Vel = electronic_couplings != 0
for ii in range(3):
    mean_electronic_coupling[ii] = np.mean(electronic_couplings[:,ii][mask_Vel[:,ii]])
print(mean_electronic_coupling)

np.save('excitation_energies.npy', excitation_energies) 
np.save('electronic_couplings.npy', electronic_couplings) 

#====================================================================
# Calculate the transition dipole moment for protons from v=0 to other vibronic states for phase matching
# We fisrt make sure that for each frame, LES0, LEPT0, CSS0 wfcs are positive
#====================================================================

max_idx_LES0 = np.argmax(np.abs(LES_proton_wfcs[:,0]), axis=1)
max_idx_LEPT0 = np.argmax(np.abs(LEPT_proton_wfcs[:,0]), axis=1)
max_idx_CSS0 = np.argmax(np.abs(CSS_proton_wfcs[:,0]), axis=1)

ii = np.arange(nframe)
sign_LES0 = np.sign(LES_proton_wfcs[ii,0,max_idx_LES0])
sign_LEPT0 = np.sign(LEPT_proton_wfcs[ii,0,max_idx_LEPT0])
sign_CSS0 = np.sign(CSS_proton_wfcs[ii,0,max_idx_CSS0])
LES_proton_wfcs[:,0] *= sign_LES0[:,None]
LEPT_proton_wfcs[:,0] *= sign_LEPT0[:,None]
CSS_proton_wfcs[:,0] *= sign_CSS0[:,None]

proton_transition_dipoles_LES = np.zeros([nframe, nvib])
proton_transition_dipoles_LEPT = np.zeros([nframe, nvib])
proton_transition_dipoles_CSS = np.zeros([nframe, nvib])
for ii in range(nframe):
    for u in range(nvib):
        proton_transition_dipoles_LES[ii,u] = simps(LES_proton_wfcs[ii,0]*LES_proton_wfcs[ii,u]*rp, rp)
        proton_transition_dipoles_LEPT[ii,u] = simps(LES_proton_wfcs[ii,0]*LEPT_proton_wfcs[ii,u]*rp, rp)
        proton_transition_dipoles_CSS[ii,u] = simps(LES_proton_wfcs[ii,0]*CSS_proton_wfcs[ii,u]*rp, rp)

def fix_random_signs(A):
    """
    Removes random sign flips along the first axis (t) of array A,
    preserving natural zero crossings and ignoring structural zeros.
    """
    t, n = A.shape
    # Make a copy to avoid mutating the original data
    A_corrected = A.copy()
    relative_signs = np.ones_like(A)

    # Track the 'active' sign multiplier for each of the n columns
    # We start assuming the first row's sign is our baseline (1.0)
    current_signs = np.ones(n)

    # Track the last valid (non-zero) value seen in each column to calculate derivatives
    # Initialize with the first row
    last_valid_values = A_corrected[0, :].copy()

    for i in range(1, t):
        # 1. Apply the currently accumulated sign flip state to the current row
        A_corrected[i, :] *= current_signs
        relative_signs[i, :] *= current_signs

        # 2. Identify where data is valid (not a collection glitch)
        # We need both the current point and the last seen point to be non-zero
        valid_mask = (A_corrected[i, :] != 0) & (last_valid_values != 0)

        if np.any(valid_mask):
            # Calculate what the step looks like with the current sign
            dist_same = np.abs(A_corrected[i, :] - last_valid_values)

            # Calculate what the step would look like if we flipped the sign
            dist_flipped = np.abs((-A_corrected[i, :]) - last_valid_values)

            # A sign flip is detected if flipping the current value brings it
            # significantly closer to the last valid value.
            flip_mask = valid_mask & (dist_flipped < dist_same)

            # 3. Update the tracking signs and the row itself where flips are needed
            current_signs[flip_mask] *= -1.0
            A_corrected[i, flip_mask] *= -1.0
            relative_signs[i, flip_mask] *= -1.0

        # 4. Update our history of last valid values for the next iteration
        # Only overwrite columns where the current element is non-zero
        live_elements = A_corrected[i, :] != 0
        last_valid_values[live_elements] = A_corrected[i, live_elements]

    return relative_signs, A_corrected

#sign_proton_LES = np.sign(proton_transition_dipoles_LES)
#sign_proton_LEPT = np.sign(proton_transition_dipoles_LEPT)
#sign_proton_CSS = np.sign(proton_transition_dipoles_CSS)
#relative_sign_proton_LES = sign_proton_LES/sign_proton_LES[0][None,:]
#relative_sign_proton_LEPT = sign_proton_LEPT/sign_proton_LEPT[0][None,:]
#relative_sign_proton_CSS = sign_proton_CSS/sign_proton_CSS[0][None,:] 

relative_sign_proton_LES, _ = fix_random_signs(proton_transition_dipoles_LES)
relative_sign_proton_LEPT, _ = fix_random_signs(proton_transition_dipoles_LEPT)
relative_sign_proton_CSS, _ = fix_random_signs(proton_transition_dipoles_CSS)

LES_proton_wfcs[:,1:,:] *= relative_sign_proton_LES[:,1:,None]
LEPT_proton_wfcs[:,1:,:] *= relative_sign_proton_LEPT[:,1:,None]
CSS_proton_wfcs[:,1:,:] *= relative_sign_proton_CSS[:,1:,None]

"""
import matplotlib.pyplot as plt
for v in range(5):
    mask = proton_transition_dipoles_LES[:,v] != 0
    #plt.plot(np.arange(nframe)[mask], relative_sign_proton_LES[:,v][mask], 'b-')
    #plt.plot(np.arange(nframe)[mask], relative_sign_proton_LEPT[:,v][mask], 'r-')
    #plt.plot(np.arange(nframe)[mask], relative_sign_proton_CSS[:,v][mask], '-', color='darkgreen')
    plt.plot(np.arange(nframe)[mask], (proton_transition_dipoles_LES[:,v]*relative_sign_proton_LES[:,v])[mask], 'b-')
    plt.plot(np.arange(nframe)[mask], (proton_transition_dipoles_LEPT[:,v]*relative_sign_proton_LEPT[:,v])[mask], 'r-')
    plt.plot(np.arange(nframe)[mask], (proton_transition_dipoles_CSS[:,v]*relative_sign_proton_CSS[:,v])[mask], '-', color='darkgreen')
    plt.plot(np.arange(nframe)[mask], np.zeros(nframe)[mask], 'k--')
    plt.show()
    plt.clf()
#exit()
"""

#====================================================================
# calculate the proton overlap for each frame
#====================================================================
proton_overlap_integrals = np.zeros([nframe, nstates, nstates])
for ii in range(nframe):
    for u in range(nvib):
        for v in range(nvib):
            Suv_LES_LEPT = simps(LES_proton_wfcs[ii,u]*LEPT_proton_wfcs[ii,v], rp)
            Suv_LES_CSS = simps(LES_proton_wfcs[ii,u]*CSS_proton_wfcs[ii,v], rp)
            Suv_LEPT_CSS = simps(LEPT_proton_wfcs[ii,u]*CSS_proton_wfcs[ii,v], rp)
            proton_overlap_integrals[ii,u,nvib+v] = Suv_LES_LEPT
            proton_overlap_integrals[ii,u,2*nvib+v] = Suv_LES_CSS
            proton_overlap_integrals[ii,nvib+u,2*nvib+v] = Suv_LEPT_CSS

proton_overlap_integrals += proton_overlap_integrals.transpose(0,2,1)

#====================================================================
# construct system Hamiltonian
#====================================================================
Hamiltonian = np.zeros([nframe, nstates, nstates])

for ii in range(nframe):
    Vel_LES_LEPT_block = np.ones((nvib,nvib))*electronic_couplings[ii,0]
    Vel_LES_CSS_block = np.ones((nvib,nvib))*electronic_couplings[ii,1]
    Vel_LEPT_CSS_block = np.ones((nvib,nvib))*electronic_couplings[ii,2]

    Vel_block = np.block([[np.zeros((nvib,nvib)), Vel_LES_LEPT_block, Vel_LES_CSS_block],
                          [Vel_LES_LEPT_block, np.zeros((nvib,nvib)), Vel_LEPT_CSS_block],
                          [Vel_LES_CSS_block, Vel_LEPT_CSS_block, np.zeros((nvib,nvib))]])
    #Hamiltonian[ii] = np.diag(excitation_energies[ii]) + Vel_block
    Hamiltonian[ii] = np.diag(excitation_energies[ii]) + proton_overlap_integrals[ii]*Vel_block

print(np.sum(Hamiltonian, axis=0)/(nframe-cnt))
np.save('Hamiltonian.npy', Hamiltonian)
"""
#====================================================================
# construct system Hamiltonian with Condon approx. for Vel
#====================================================================
Hamiltonian_Condon = np.zeros([nframe, nstates, nstates])

for ii in range(nframe):
    Vel_LES_LEPT_block = np.ones((nvib,nvib))*mean_electronic_coupling[0]
    Vel_LES_CSS_block = np.ones((nvib,nvib))*mean_electronic_coupling[1]
    Vel_LEPT_CSS_block = np.ones((nvib,nvib))*mean_electronic_coupling[2]

    Vel_block = np.block([[np.zeros((nvib,nvib)), Vel_LES_LEPT_block, Vel_LES_CSS_block],
                          [Vel_LES_LEPT_block, np.zeros((nvib,nvib)), Vel_LEPT_CSS_block],
                          [Vel_LES_CSS_block, Vel_LEPT_CSS_block, np.zeros((nvib,nvib))]])
    Hamiltonian_Condon[ii] = np.diag(excitation_energies[ii]) + proton_overlap_integrals[ii]*Vel_block

#print(np.sum(Hamiltonian_Condon, axis=0)/(nframe-cnt))
np.save('Hamiltonian_Condon.npy', Hamiltonian_Condon)
"""


#====================================================================
# construct proton position matrix
#====================================================================
proton_pos_mat = np.zeros([nframe, nstates, nstates])

all_proton_wfcs = np.concatenate([LES_proton_wfcs, LEPT_proton_wfcs, CSS_proton_wfcs], axis=1)

for ii in range(nframe):
    for u in range(nstates):
        for v in range(nstates):
            if u//nvib == v//nvib:
                rp_uv = simps(all_proton_wfcs[ii,u]*all_proton_wfcs[ii,v]*rp, rp)
                proton_pos_mat[ii, u, v] = rp_uv

print(np.sum(proton_pos_mat, axis=0)/(nframe-cnt))
np.save('proton_pos_mat.npy', proton_pos_mat)
