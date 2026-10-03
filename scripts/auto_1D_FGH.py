import numpy as np
import re
from ase import Atoms
from ase.calculators.qchem_norename import QChem
from ase.io import read, write
from ase.optimize import LBFGS
from ase.constraints import FixAtoms
import matplotlib.pyplot as plt
from pyPCET import FGH_1D
from scipy.integrate import simpson as simps
from pyPCET.units import massH, A2Bohr, eV2Ha, Ha2eV, kB
from scipy.optimize import curve_fit, linear_sum_assignment
from scipy.interpolate import splrep, BSpline
from scipy.signal import find_peaks


# This script is used to automate the 1D FGH calculation, which provides the excitation energies of all vibronic states
# associated with the LES, CSS, and LEPT state at any given geometry as well as the vibronic couplings
# The following steps will be performed

# Step1: 
# Define the proton coordinate. We define the proton coordinate as the line connecting the optimized 
# proton positions of the proton near its donor or acceptor on the S1 state 

# Step2:
# Move the proton along the proton coordinate and perform LR-TDA-TDDFT calculations for each proton position
# These calculations will run sequentially. For this system and level-of-theory, it would take ~3h to finish

# Step3:
# Read the output of TDDFT calculations and identify the LES, CSS, and LEPT state. Read their energies from file
# Along with the TDDFT calculation, the population of electrons and holes on each atom is calculated
# We will identify the character of each excited state based on the electron and hole population on the energy donor (An) and acceptor (PhOH-py)

# Step4:
# Perform diabatzation for those rp values where the LES, LEPT state, and CSS are the S1--S3 states
# replace the adiabatic energies of these points by the diabatic energies
# and calculate the electronic coupling among the three states
# We assume Vel is independent of the proton coordinate
# The calculated couplings, along with the transition dipole moments will be saved
# The latter is used for phase matching

# Step5:
# Perform 1D FGH calculations and save the results (energies and wfcs) and plots
# The plot is used to manually check if something went wrong, leading to unsmooth proton potential energy profiles


class Auto1DFGH(object):
    def __init__(self, atoms, proton_index, nt, nstates_tddft, functional, basis, n_proton_grid, Donor_indices, Acceptor_indices):
        self.atoms = atoms
        self.natoms = len(self.atoms)
        self.proton_index = proton_index

        # parameters for tddft calculations
        self.nt = nt
        self.nstates_tddft = nstates_tddft
        self.functional = functional
        self.basis = basis

        # number of grid points for proton potential calculation
        self.n_proton_grid = n_proton_grid
        
        # mask for the donor and acceptor
        self.mask_donor = [True if index in Donor_indices else False for index in range(self.natoms)]
        self.mask_acceptor = [True if index in Acceptor_indices else False for index in range(self.natoms)]


    def optimize_proton_positions(self, pyN_index, pyC4_index, NH_length, fmax=0.01, max_iter_opt=100):
        # Step 1: excited state optimization of the proton on donor or acceptor with other nuclei fixed
        # Two constrained optimization will be performed using ASE. The initial proton position for the keto form is defined as NH_distance away from 
        # the N atom along the line connecting C4 and N atom
        
        enol = self.atoms.copy()
        keto = self.atoms.copy()
        positions = keto.get_positions()
        H_pos_new = NH_length*(positions[pyN_index]-positions[pyC4_index])/np.linalg.norm(positions[pyN_index]-positions[pyC4_index])+positions[pyN_index]
        positions[proton_index] = H_pos_new
        keto.set_positions(positions)

        enol_calc = QChem(label='opt/enol_opt',
                          nt=self.nt,
                          method='CIS',
                          exchange=self.functional,
                          basis=self.basis,
                          CIS_N_Roots=self.nstates_tddft,
                          CIS_triplets='False',
                          CIS_STATE_DERIV=1,
                          RPA='False',
                          save=False)

        keto_calc = QChem(label='opt/keto_opt',
                          nt=self.nt,
                          method='CIS',
                          exchange=functional,
                          basis=basis,
                          CIS_N_Roots=self.nstates_tddft,
                          CIS_triplets='False',
                          CIS_STATE_DERIV=1,
                          save=False)

        enol.calc = enol_calc
        keto.calc = keto_calc

        c = FixAtoms(indices=[atom.index for atom in atoms if atom.index != proton_index])
        enol.set_constraint(c)
        keto.set_constraint(c)

        opt1 = LBFGS(enol, logfile='enol_opt.log', trajectory='enol_opt.traj')
        opt2 = LBFGS(keto, logfile='keto_opt.log', trajectory='keto_opt.traj')
        opt1.run(fmax=fmax, steps=max_iter_opt)
        opt2.run(fmax=fmax, steps=max_iter_opt)


    def set_proton_coordinate(self):
        enol = read('enol_opt.traj', index=-1)
        keto = read('keto_opt.traj', index=-1)

        pos1 = enol.get_positions()
        pos2 = keto.get_positions()

        rPT = pos2[proton_index] - pos1[proton_index]
        dPT = np.linalg.norm(rPT)
        self.nPT = rPT/dPT
        self.PT_center = 0.5*(pos1[proton_index] + pos2[proton_index]) 

        self.rp = np.linspace(np.min([-1.7*dPT/2,-0.5]), np.max([1.7*dPT/2,0.5]), self.n_proton_grid)

        return self.rp


    def run_tddft(self):
        # Step 2: SP TDDFT calculation along the proton coordinate 
        self.set_proton_coordinate()

        for i in range(self.n_proton_grid):
            proton_pos = self.rp[i]*self.nPT+self.PT_center

            struct_tmp = self.atoms.copy()
            pos_tmp = struct_tmp.get_positions()
            pos_tmp[self.proton_index] = proton_pos
            struct_tmp.set_positions(pos_tmp)

            calc = QChem(label=f'scan_pot/{i:02d}',
                          method='CIS',
                          exchange=self.functional,
                          basis=self.basis,
                          CIS_N_Roots=self.nstates_tddft,
                          CIS_triplets='False',
                          RPA='False',
                          nt=8,
                          CIS_MULLIKEN='True',
                          CIS_AMPL_ANAL='True',
                          save=False)

            struct_tmp.calc = calc
            struct_tmp.calc.calculate(atoms=struct_tmp, properties=['energy'])


    def read_adiabatic_energies(self):
        # Step 3
        if not hasattr(self, 'rp'):
            self.set_proton_coordinate()

        self.i_LES = np.zeros(self.n_proton_grid, dtype=int)
        self.i_LEPT = np.zeros(self.n_proton_grid, dtype=int)
        self.i_CSS = np.zeros(self.n_proton_grid, dtype=int)
        self.E_GS = np.zeros(n_proton_grid)
        self.E_LES = np.zeros(n_proton_grid)
        self.E_LEPT = np.zeros(n_proton_grid)
        self.E_CSS = np.zeros(n_proton_grid)
        self.mu_LES = np.zeros((n_proton_grid,3))
        self.mu_LEPT = np.zeros((n_proton_grid,3))
        self.mu_CSS = np.zeros((n_proton_grid,3))
        for i in range(n_proton_grid):
            print(i, self.rp[i])
            if i < 4 or i > 15:
                self.i_LES[i], self.i_LEPT[i], self.i_CSS[i], self.E_GS[i], self.E_LES[i], self.E_LEPT[i], self.E_CSS[i], self.mu_LES[i], self.mu_LEPT[i], self.mu_CSS[i] = read_qchem_TDDFT_output(f'scan_pot/{i:02d}.out', self.natoms, self.nstates_tddft, self.mask_donor, self.mask_acceptor, nstates_chk=5)
            else:
                self.i_LES[i], self.i_LEPT[i], self.i_CSS[i], self.E_GS[i], self.E_LES[i], self.E_LEPT[i], self.E_CSS[i], self.mu_LES[i], self.mu_LEPT[i], self.mu_CSS[i] = read_qchem_TDDFT_output(f'scan_pot/{i:02d}.out', self.natoms, self.nstates_tddft, self.mask_donor, self.mask_acceptor, nstates_chk=4)
            #self.E_GS[i], self.E_LES[i], self.E_LEPT[i], self.E_CSS[i] = read_qchem_TDDFT_output(f'scan_pot/{i:02d}.out', self.natoms, self.nstates_tddft, manual_assign=True, i_LES=2, i_LEPT=0, i_CSS=1)


        # find the data points when the LES, LEPT state, and CSS are the lowest 3 states
        # these will be used for diabatization in step 4
        self.indices_diabatize = []
        for ii, (ii_LES, ii_LEPT, ii_CSS) in enumerate(zip(self.i_LES, self.i_LEPT, self.i_CSS)):
            if set([ii_LES, ii_LEPT, ii_CSS]) == set([0,1,2]):
                self.indices_diabatize.append(ii)
        # exclude the first and last points for diabatization
        # and fill in the indices if the previous auto identification fail for certain points
        self.indices_diabatize = range(self.indices_diabatize[1], self.indices_diabatize[-1])

        self.get_reference_transition_dipole()

        return self.i_LES, self.i_LEPT, self.i_CSS, self.E_GS, self.E_LES, self.E_LEPT, self.E_CSS

    
    def get_reference_transition_dipole(self):
        # after diabatization, we use the transition dipole moment to identify the diabatic states
        # read the transition dipole moment at the corresponding equilibrium rp for each state
        irp_min_LES = self.E_LES.tolist().index(np.nanmin(self.E_LES))
        irp_min_LEPT = self.E_LEPT.tolist().index(np.nanmin(self.E_LEPT))
        irp_min_CSS = self.E_CSS.tolist().index(np.nanmin(self.E_CSS))

        #self.mu_LES_ref = self.mu_LES[irp_min_LES]
        #self.mu_LEPT_ref = self.mu_LEPT[irp_min_LEPT]
        #self.mu_CSS_ref = self.mu_CSS[irp_min_CSS]

        # the order is LES, LEPT state, CSS
        self.transition_dipoles_ref = np.array([self.mu_LES[irp_min_LES], self.mu_LEPT[irp_min_LEPT], self.mu_CSS[irp_min_CSS]])
        print(irp_min_LES, irp_min_LEPT, irp_min_CSS)
        print(self.transition_dipoles_ref)


    def diabatization(self):
        # Step 4: when the LES, LEPT state, and CSS are the first three excited states, they usually mix, leading to humps in the proton potential
        # perform dibatization for these points for cleaner proton potentials
        # for the other rp values, the diabatization is not always reliable, and the adiabatic states and the diabatic states should be essentially equivalent
        # test calculations shows that this diabatization can smoothen the proton potential 
        if not hasattr(self, 'rp'):
            self.set_proton_coordinate()

        extra_rem = """
        $localized_diabatization
           On the next line, list which excited adiabatic states we want to mix.
           1 2 3
        $end
        """

        for i in self.indices_diabatize:
            proton_pos = self.rp[i]*self.nPT+self.PT_center

            struct_tmp = self.atoms.copy()
            pos_tmp = struct_tmp.get_positions()
            pos_tmp[self.proton_index] = proton_pos
            struct_tmp.set_positions(pos_tmp)

            calc = QChem(label=f'diabatization/{i:02d}',
                          method='CIS',
                          exchange=self.functional,
                          basis=self.basis,
                          CIS_N_Roots=self.nstates_tddft,
                          CIS_triplets='False',
                          RPA='False',
                          nt=self.nt,
                          CIS_MULLIKEN='True',
                          CIS_AMPL_ANAL='True',
                          LOC_CIS_OV_SEPARATE=False,
                          ER_CIS_NUMSTATE=3,
                          extra_rem=extra_rem,
                          save=False)

            struct_tmp.calc = calc
            struct_tmp.calc.calculate(atoms=struct_tmp, properties=['energy'])


    def diabatization_rp0(self):
        # perform tddft calculation followed by diabatization with rp=0
        # this step is used to get the reference transition dipole moment for phase matching of the couplings
        if not hasattr(self, 'rp'):
            self.set_proton_coordinate()

        proton_pos = self.PT_center

        struct_tmp = self.atoms.copy()
        pos_tmp = struct_tmp.get_positions()
        pos_tmp[self.proton_index] = proton_pos
        struct_tmp.set_positions(pos_tmp)

        if self.indices_diabatize[0] < self.n_proton_grid/2 and self.indices_diabatize[-1] > self.n_proton_grid/2: 
            indices = [0,1,2]
        else:
            calc = QChem(label=f'scan_pot/rp0',
                          method='CIS',
                          exchange=self.functional,
                          basis=self.basis,
                          CIS_N_Roots=self.nstates_tddft,
                          CIS_triplets='False',
                          RPA='False',
                          nt=8,
                          CIS_MULLIKEN='True',
                          CIS_AMPL_ANAL='True',
                          save=False)

            struct_tmp.calc = calc
            struct_tmp.calc.calculate(atoms=struct_tmp, properties=['energy'])
        
            i_LES, i_LEPT, i_CSS, _1, _2, _3, _4, _5, _6, _7 = read_qchem_TDDFT_output(f'scan_pot/rp0.out', self.natoms, self.nstates_tddft, self.mask_donor, self.mask_acceptor, nstates_chk=4)

            indices = [i_LES, i_LEPT, i_CSS]
            indices.sort()


        extra_rem = """
        $localized_diabatization
           On the next line, list which excited adiabatic states we want to mix.
           {i1:d} {i2:d} {i3:d}
        $end
        """

        calc = QChem(label=f'diabatization/rp0',
                      method='CIS',
                      exchange=self.functional,
                      basis=self.basis,
                      CIS_N_Roots=self.nstates_tddft,
                      CIS_triplets='False',
                      RPA='False',
                      nt=self.nt,
                      CIS_MULLIKEN='True',
                      CIS_AMPL_ANAL='True',
                      LOC_CIS_OV_SEPARATE=False,
                      ER_CIS_NUMSTATE=3,
                      extra_rem=extra_rem.format(i1=indices[0]+1,i2=indices[1]+1,i3=indices[2]+1),
                      save=False)

        struct_tmp.calc = calc
        struct_tmp.calc.calculate(atoms=struct_tmp, properties=['energy'])


    def read_diabatic_energies_and_electronic_couplings(self):
        self.transition_dipoles_LES = np.zeros((len(self.indices_diabatize),3))
        self.transition_dipoles_LEPT = np.zeros((len(self.indices_diabatize),3))
        self.transition_dipoles_CSS = np.zeros((len(self.indices_diabatize),3))
        self.Vel_LES_LEPT = np.zeros(len(self.indices_diabatize))
        self.Vel_LES_CSS = np.zeros(len(self.indices_diabatize))
        self.Vel_LEPT_CSS = np.zeros(len(self.indices_diabatize))

        for i in self.indices_diabatize:
            diabatH, transition_dipole_diabat = read_qchem_ERcoupling_results(f'diabatization/{i:02d}.out', self.nstates_tddft, [0,1,2])

            i_LES, i_LEPT, i_CSS = match_vectors(self.transition_dipoles_ref, transition_dipole_diabat)
            try:
                self.E_LES[i] = np.diag(diabatH)[i_LES]
                self.transition_dipoles_LES[i-self.indices_diabatize[0]] = transition_dipole_diabat[i_LES]
            except IndexError:
                pass
            try:
                self.E_LEPT[i] = np.diag(diabatH)[i_LEPT]
                self.transition_dipoles_LEPT[i-self.indices_diabatize[0]] = transition_dipole_diabat[i_LEPT]
            except IndexError:
                pass
            try:
                self.E_CSS[i] = np.diag(diabatH)[i_CSS]
                self.transition_dipoles_CSS[i-self.indices_diabatize[0]] = transition_dipole_diabat[i_CSS]
            except IndexError:
                pass

            try:
                self.Vel_LES_LEPT[i-self.indices_diabatize[0]] = diabatH[i_LES, i_LEPT]*Ha2eV
                self.Vel_LES_CSS[i-self.indices_diabatize[0]] = diabatH[i_LES, i_CSS]*Ha2eV
                self.Vel_LEPT_CSS[i-self.indices_diabatize[0]] = diabatH[i_LEPT, i_CSS]*Ha2eV
            except IndexError:
                self.Vel_LES_LEPT[i-self.indices_diabatize[0]] = np.nan
                self.Vel_LES_CSS[i-self.indices_diabatize[0]] = np.nan
                self.Vel_LEPT_CSS[i-self.indices_diabatize[0]] = np.nan

        # match the phase by monitoring the transition_dipole_moment
        relative_sign_LES = match_phase(self.transition_dipoles_LES)
        relative_sign_LEPT = match_phase(self.transition_dipoles_LEPT)
        relative_sign_CSS = match_phase(self.transition_dipoles_CSS)

        self.transition_dipoles_LES *= relative_sign_LES[:,None]
        self.transition_dipoles_LEPT *= relative_sign_LEPT[:,None]
        self.transition_dipoles_CSS *= relative_sign_CSS[:,None]
        self.Vel_LES_LEPT *= (relative_sign_LES*relative_sign_LEPT)
        self.Vel_LES_CSS *= (relative_sign_LES*relative_sign_CSS)
        self.Vel_LEPT_CSS *= (relative_sign_LEPT*relative_sign_CSS)

        print()
        print(self.Vel_LES_LEPT)
        print(self.Vel_LES_CSS)
        print(self.Vel_LEPT_CSS)
        print(self.transition_dipoles_LES)
        print(self.transition_dipoles_LEPT)
        print(self.transition_dipoles_CSS)

        with open('electronic_couplings_ave.dat', 'w') as outfp:
            outfp.write('Average electronic coupling over rp\n')
            outfp.write(f'Electronic coupling LES-LEPT (eV) = {np.mean(self.Vel_LES_LEPT):.6f}\n')
            outfp.write(f'Electronic coupling LES-CSS (eV) = {np.mean(self.Vel_LES_CSS):.6f}\n')
            outfp.write(f'Electronic coupling LEPT-CSS (eV) = {np.mean(self.Vel_LEPT_CSS):.6f}\n')

        transition_dipoles = np.row_stack([np.mean(self.transition_dipoles_LES, axis=0), 
                                            np.mean(self.transition_dipoles_LEPT, axis=0),
                                            np.mean(self.transition_dipoles_CSS, axis=0)])
        np.save('transition_dipoles_ave.npy', transition_dipoles)


    def read_electronic_couplings_rp0(self):
        if self.indices_diabatize[0] < self.n_proton_grid/2 and self.indices_diabatize[-1] > self.n_proton_grid/2: 
            indices = [0,1,2]
        else:
            i_LES, i_LEPT, i_CSS, _1, _2, _3, _4, _5, _6, _7 = read_qchem_TDDFT_output(f'scan_pot/rp0.out', self.natoms, self.nstates_tddft, self.mask_donor, self.mask_acceptor, nstates_chk=4)
            indices = [i_LES, i_LEPT, i_CSS]
            indices.sort()

        diabatH, transition_dipole_diabat = read_qchem_ERcoupling_results(f'diabatization/rp0.out', self.nstates_tddft, indices)

        i_LES, i_LEPT, i_CSS = match_vectors(self.transition_dipoles_ref, transition_dipole_diabat)

        with open('electronic_couplings_rp0.dat', 'w') as outfp:
            outfp.write('Electronic coupling at rp = 0\n')
            outfp.write(f'Electronic coupling LES-LEPT (eV) = {diabatH[i_LES, i_LEPT]*Ha2eV:.6f}\n')
            outfp.write(f'Electronic coupling LES-CSS (eV) = {diabatH[i_LES,i_CSS]*Ha2eV:.6f}\n')
            outfp.write(f'Electronic coupling LEPT-CSS (eV) = {diabatH[i_LEPT, i_CSS]*Ha2eV:.6f}\n')

        transition_dipoles = np.row_stack([transition_dipole_diabat[i_LES],
                                           transition_dipole_diabat[i_LEPT],
                                           transition_dipole_diabat[i_CSS]])
        np.save('transition_dipoles_rp0.npy', transition_dipoles)


    def run_FGH(self, FGH_NStates=10, FGH_grid=512, rp_min=-1.2, rp_max=1.2, bspline_s=5e-3, plot=True, NStates_show=4):
        if not hasattr(self, 'rp'):
            self.set_proton_coordinate()

        E0 = np.min(self.E_GS)
        E_GS = (self.E_GS - E0)*Ha2eV
        E_LES = (self.E_LES - E0)*Ha2eV
        E_LEPT = (self.E_LEPT - E0)*Ha2eV
        E_CSS = (self.E_CSS - E0)*Ha2eV

        GSProtonPot = bspline(self.rp, E_GS, s=bspline_s)
        LESProtonPot = bspline(self.rp, E_LES, s=bspline_s)
        LEPTProtonPot = bspline(self.rp, E_LEPT, s=bspline_s)
        CSSProtonPot = bspline(self.rp, E_CSS, s=bspline_s)

        rp_fine_grid = np.linspace(rp_min,rp_max,FGH_grid)

        # sometimes the calculated TDDFT energies are noisy due to mixing with higher excited states
        # and dibatization does not always work when unwanted states start mixing
        # We check the smoothness of the fitted proton potentials, if it is not smooth, re-fit using a increased bspline_s
        # Meanwhile, raise a warning to the user 
        bspline_s1 = bspline_s
        bspline_s2 = bspline_s
        bspline_s3 = bspline_s
        while not check_smoothness(LESProtonPot(rp_fine_grid)):
            bspline_s1 *= 2
            with open('WARNING', 'a') as f:
                f.write(f'The proton potential for LES is not smooth, increase bspline_s to {bspline_s1:.3e} for a smoother potential. Note that this may smear some detail in the proton potential. \n')
            LESProtonPot = bspline(self.rp, E_LES, s=bspline_s1)
        while not check_smoothness(LEPTProtonPot(rp_fine_grid)):
            bspline_s2 *= 2
            with open('WARNING', 'a') as f:
                f.write(f'The proton potential for LEPT state is not smooth, increase bspline_s to {bspline_s2:.3e} for a smoother potential. Note that this may smear some detail in the proton potential. \n')
            LEPTProtonPot = bspline(self.rp, E_LEPT, s=bspline_s2)
        while not check_smoothness(CSSProtonPot(rp_fine_grid)):
            bspline_s3 *= 2
            with open('WARNING', 'a') as f:
                f.write(f'The proton potential for CSS is not smooth, increase bspline_s to {bspline_s3:.3e} for a smoother potential. Note that this may smear some detail in the proton potential. \n')
            CSSProtonPot = bspline(self.rp, E_CSS, s=bspline_s3)

        Evib_GS, wfc_GS = calc_proton_vibrational_states(rp_fine_grid, GSProtonPot(rp_fine_grid), NStates=FGH_NStates)
        Evib_LES, wfc_LES = calc_proton_vibrational_states(rp_fine_grid, LESProtonPot(rp_fine_grid), NStates=FGH_NStates)
        Evib_LEPT, wfc_LEPT = calc_proton_vibrational_states(rp_fine_grid, LEPTProtonPot(rp_fine_grid), NStates=FGH_NStates)
        Evib_CSS, wfc_CSS = calc_proton_vibrational_states(rp_fine_grid, CSSProtonPot(rp_fine_grid), NStates=FGH_NStates)

        # plot the wave functions
        if plot:
            plot_proton_wavefunctions(rp_fine_grid, GSProtonPot, LESProtonPot, LEPTProtonPot, CSSProtonPot, Evib_GS, wfc_GS, Evib_LES, wfc_LES, Evib_LEPT, wfc_LEPT, Evib_CSS, wfc_CSS, NStates_show=NStates_show)
        # write the energies to file
        with open('vibronic_energies.dat', 'w') as outfp:
            outfp.write('#GS\t\tLES\t\tLEPT\t\tCSS\n')
            for i in range(FGH_NStates):
                outfp.write(f'{Evib_GS[i]:.6f}\t{Evib_LES[i]:.6f}\t{Evib_LEPT[i]:.6f}\t{Evib_CSS[i]:.6f}\n')

        np.save('LES_proton_wfcs.npy', wfc_LES)
        np.save('LEPT_proton_wfcs.npy', wfc_LEPT)
        np.save('CSS_proton_wfcs.npy', wfc_CSS)

        # calculate the crossing points of the 1D proton potentials
        #rp_tmp = np.linspace(-0.5,0.5,FGH_grid)
        #self.rp_LES_LEPT_cross = find_crossing_point(rp_tmp, LESProtonPot(rp_tmp), LEPTProtonPot(rp_tmp))
        #self.rp_LES_CSS_cross = find_crossing_point(rp_tmp, LESProtonPot(rp_tmp), CSSProtonPot(rp_tmp))
        #self.rp_LEPT_CSS_cross = find_crossing_point(rp_tmp, LEPTProtonPot(rp_tmp), CSSProtonPot(rp_tmp))

        #print(self.rp_LES_LEPT_cross)
        #print(self.rp_LES_CSS_cross)
        #print(self.rp_LEPT_CSS_cross)


def read_qchem_TDDFT_output(filename, natoms, nstates, mask_donor, mask_acceptor, nstates_chk=99, manual_assign=False, pop_thresh=0.5, **kwargs):
    # nstates is the number of states calculated in a TDDFT calculation
    # nstates_chk is the number of states we want to examine their character
    # set nstates_chk = 5 on the edge of the proton potantial (large |rp|) and 4 close to the center (small |rp|)
    if nstates_chk > nstates:
        nstates_chk = nstates

    e_pop = np.zeros([natoms,nstates])
    h_pop = np.zeros([natoms,nstates])
    ES_energies = np.zeros([nstates])
    transition_dipoles = np.zeros((nstates, 3))

    with open(filename) as infp:
        lines = infp.readlines()
        #state_cnt = 0
        for i,line in enumerate(lines):
            if line.startswith(' Total energy ='):
                E_GS = float(line.split()[-1])
                #state_cnt += 1
            if line.startswith(' Total energy for state '):
                i_state, E_state = line.split()[4:6]
                if int(i_state[:-1])-1 >= nstates:
                    continue
                ES_energies[int(i_state[:-1])-1] =float(E_state)
            elif line.startswith('    Trans. Mom.'):
                transition_dipoles[int(i_state[:-1])-1, :] = [float(dat) for dat in line.split()[2:8:2]]
            if line.startswith('  Loewdin analysis of TDA State'):
                i_state = int(line.split()[-1]) 
                if i_state > nstates:
                    continue
                for j in range(i+4,i+4+natoms):
                    i_atom, e_pop_i, h_pop_i, _ = lines[j].split()
                    e_pop[int(i_atom)-1,i_state-1] = float(e_pop_i)
                    h_pop[int(i_atom)-1,i_state-1] = float(h_pop_i)

    donor_e_pop = np.sum(e_pop[mask_donor],axis=0)
    donor_h_pop = np.sum(h_pop[mask_donor],axis=0)
    acceptor_e_pop = np.sum(e_pop[mask_acceptor],axis=0)
    acceptor_h_pop = np.sum(h_pop[mask_acceptor],axis=0)

    print('>>> electron population')
    print('donor', donor_e_pop)
    print('acceptor', acceptor_e_pop)
    print('>>> hole population')
    print('donor', donor_h_pop)
    print('acceptor', acceptor_h_pop)

    mask_LES = (np.abs(donor_e_pop) > np.abs(acceptor_e_pop)) * (np.abs(donor_h_pop) > np.abs(acceptor_h_pop))
    mask_CSS = (np.abs(donor_e_pop) > np.abs(acceptor_e_pop)) * (np.abs(acceptor_h_pop) > np.abs(donor_h_pop))
    mask_LEPT = (np.abs(acceptor_e_pop) > np.abs(donor_e_pop)) * (np.abs(acceptor_h_pop) > np.abs(donor_h_pop))
    #mask_LES *= ((np.abs(donor_e_pop) > pop_thresh) * (np.abs(donor_h_pop) > pop_thresh))
    #mask_CSS *= ((np.abs(donor_e_pop) > pop_thresh) * (np.abs(acceptor_h_pop) > pop_thresh))
    #mask_LEPT *= ((np.abs(acceptor_e_pop) > pop_thresh) * (np.abs(acceptor_h_pop) > pop_thresh))

    #if True not in mask_LES[:5]:
    #    mask_LES = (np.abs(donor_e_pop) > pop_thresh) * (np.abs(donor_h_pop) > pop_thresh)
    #if True not in mask_CSS[:5]:
    #    mask_CSS = (np.abs(donor_e_pop) > pop_thresh) * (np.abs(acceptor_h_pop) > pop_thresh)
    #if True not in mask_LEPT[:5]:
    #    mask_LEPT = (np.abs(acceptor_e_pop) > pop_thresh) * (np.abs(acceptor_h_pop) > pop_thresh)

    print('LES', mask_LES)
    print('LEPT', mask_LEPT)
    print('CSS', mask_CSS)

    # sometimes the states are miss-identified, we will manually assign the states
    if manual_assign:
        i_LES = kwargs['i_LES']
        i_LEPT = kwargs['i_LEPT']
        i_CSS = kwargs['i_CSS']
        E_LES = ES_energies[i_LES]
        E_LEPT = ES_energies[i_LEPT]
        E_CSS = ES_energies[i_CSS]
    else:
        # sometimes the state cannot be identified, we will skip these points 
        try:
            i_LES = mask_LES[:nstates_chk].tolist().index(True)
            E_LES = ES_energies[i_LES]
            mu_LES = transition_dipoles[i_LES]
        except ValueError:
            i_LES = 999999
            E_LES = np.nan
            mu_LES = np.nan
        try:
            i_LEPT = mask_LEPT[:nstates_chk].tolist().index(True)
            E_LEPT = ES_energies[i_LEPT]
            mu_LEPT = transition_dipoles[i_LEPT]
        except ValueError:
            i_LEPT = 999999
            E_LEPT = np.nan
            mu_LEPT = np.nan
        try:
            i_CSS = mask_CSS[:nstates_chk].tolist().index(True)
            E_CSS = ES_energies[i_CSS]
            mu_CSS = transition_dipoles[i_CSS]
        except ValueError:
            i_CSS = 999999
            E_CSS = np.nan
            mu_CSS = np.nan

    print(i_LES+1, i_LEPT+1, i_CSS+1, E_GS, E_LES, E_LEPT, E_CSS)
    print()
    return i_LES, i_LEPT, i_CSS, E_GS, E_LES, E_LEPT, E_CSS, mu_LES, mu_LEPT, mu_CSS


def read_qchem_ERcoupling_results(filename, Nstates_total, idx_state_locali):
    Nstates_locali = len(idx_state_locali)
    transition_dipoles = np.zeros((Nstates_total, 3))
    rotation_mat = np.zeros((Nstates_locali, Nstates_locali))
    adiabatH = np.zeros((Nstates_locali, Nstates_locali))
    diabatH = np.zeros((Nstates_locali, Nstates_locali))

    with open(filename) as f:
        lines = f.readlines()

        state_cnt = 0
        for line in lines:
            if line.startswith(' Total energy ='):
                E_GS = float(line.split()[-1])
            elif line.startswith('    Trans. Mom.'):
                transition_dipoles[state_cnt, :] = [float(dat) for dat in line.split()[2:8:2]]
                state_cnt += 1
            elif line.startswith('showmatrix final adiabatic'):
                pair, value = line.split()[-3::2]
                i,j = [int(dat) for dat in re.split(r'[(,)]', pair)[-3:-1]]
                rotation_mat[i,j] = float(value)
            elif line.startswith('showmatrix adiabatH'):
                pair, value = line.split()[-3::2]
                i,j = [int(dat) for dat in re.split(r'[(,)]', pair)[-3:-1]]
                adiabatH[i,j] = float(value)
            elif line.startswith('showmatrix diabatH'):
                pair, value = line.split()[-3::2]
                i,j = [int(dat) for dat in re.split(r'[(,)]', pair)[-3:-1]]
                diabatH[i,j] = float(value)


    transition_dipoles_diabat = np.matmul(rotation_mat.T, transition_dipoles[idx_state_locali])
    diabatH += np.eye(Nstates_locali)*E_GS

    # returned values are in a.u.
    return diabatH, transition_dipoles_diabat


def bspline(xdata, ydata, s=0.0):
    """
    This function spline the given data using BSpline
    """
    # cleanup the nan's in ydata
    x_clean = [] 
    y_clean = []
    for i,y in enumerate(ydata):
        if not np.isnan(y):
            x_clean.append(xdata[i])
            y_clean.append(ydata[i])
        else:
            pass
    tck = splrep(x_clean, y_clean, s=s)
    def func(x):
       return BSpline(*tck)(x)
    return func


def calc_proton_vibrational_states(rp, pot, mass=massH, NStates=10):
    """
    This function calculates the proton vibrational states (energies and wave functions)
    for proton moving in ReacProtonPot and ProdProtonPot respectively. 
    """
    # calculate proton potentials on a grid, rp
    # the FGH code requires atomic units, so the units are converted
    rp_in_Bohr = rp*A2Bohr
    ngrid = len(rp_in_Bohr)
    sgrid = rp_in_Bohr[-1] - rp_in_Bohr[0]
    dx = sgrid/(ngrid-1)
    E_in_Ha = pot*eV2Ha

    # calculate the proton vibrational energies and wave fucntions for the reactant
    eigvals, eigvecs = FGH_1D(ngrid, sgrid, E_in_Ha, mass)
    ProtonEnergyLevels = eigvals[:NStates]*Ha2eV

    # the output wave functions are normalized such that \sum_i \Psi_i^2 = 1 where i is the index of grid points
    # the correct normalization is that \int \Psi^2 dr = 1
    # the normalized wave functions has unit of A^-1/2
    unnormalized_wfcs = np.transpose(eigvecs)[:NStates]
    normalized_wfcs = np.array([wfci/np.sqrt(simps(wfci*wfci, rp)) for wfci in unnormalized_wfcs])
    ProtonWaveFunctions = normalized_wfcs

    return ProtonEnergyLevels, ProtonWaveFunctions


def find_crossing_point(x, y1, y2):
    # find the point x where y1 and y2 cross
    sign = np.sign(y2-y1)
    crossing_index = np.arange(len(x)-1)[sign[:-1] != sign[1:]]
    return 0.5*(x[crossing_index]+x[crossing_index+1])


def match_vectors(array1, array2):
    # array1 and array2 are two list of vectors in different order and with an arbitrary sign
    # this function matches the vectors, and return a reordered indices in array2, where the index is the index in array 1
    # and the value is the index in array2
    assert array1.shape == array2.shape
    n = len(array1)
    
    inner_product_mat = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            inner_product_mat[i,j] = np.abs(np.inner(array1[i], array2[j]))#/np.linalg.norm(array1[i])/np.linalg.norm(array2[j]))

    indices_in_array1, indices_in_array2 = linear_sum_assignment(inner_product_mat, maximize=True)
    return indices_in_array2


def match_phase(array, ref=0):
    # the data in the 2D array can have an arbitrary +- sign
    # ref is the reference for phase matching, default is the first element in array
    dim = len(array.shape)
    assert dim == 2
    sign_data = np.sign(array[np.arange(len(array)),np.argmax(np.abs(array),axis=1)])
    sign_ref = sign_data[ref]
    relative_sign = sign_data/sign_ref

    return relative_sign


def check_smoothness(array, n_peak_thresh=2):
    # calculate the second derivative of the data
    assert len(array.shape) == 1

    div1 = np.gradient(array)[1:-1]
    div2 = np.gradient(np.gradient(array)[1:-1])[1:-1]
    peaks = find_peaks(np.abs(div2))[0]
    if len(peaks) > n_peak_thresh:
        return False
    else:
        return True


def plot_proton_wavefunctions(rp_fine_grid, GSProtonPot, LESProtonPot, LEPTProtonPot, CSSProtonPot, Evib_GS, wfc_GS, Evib_LES, wfc_LES, Evib_LEPT, wfc_LEPT, Evib_CSS, wfc_CSS, NStates_show, scale_wfc=0.06):
    color0 = 'k'
    color1 = 'b'
    color2 = 'r'
    color3 = 'darkgreen'

    fig = plt.figure(figsize=(7,5))
    gs = fig.add_gridspec(ncols=3, wspace=0)
    ax1,ax2,ax3 = gs.subplots(sharex=True, sharey=True)

    # ax1, LES
    ax1.plot(rp_fine_grid, GSProtonPot(rp_fine_grid), '-', lw=2, color=color0, label='GS')
    ax1.plot(rp_fine_grid, LESProtonPot(rp_fine_grid), '-', lw=2, color=color1, label='LES')
    #ax1.plot(rp_fine_grid, LEPTProtonPot(rp_fine_grid), '-', lw=2, color=color2, alpha=0.3)
    #ax1.plot(rp_fine_grid, CSSProtonPot(rp_fine_grid), '-', lw=2, color=color3, alpha=0.3)

    for i, (Ei, wfci) in enumerate(zip(Evib_GS[:NStates_show], wfc_GS[:NStates_show])):
        sign = 1 if np.abs(np.max(wfci)) > np.abs(np.min(wfci)) else -1
        ax1.plot(rp_fine_grid, Ei+scale_wfc*sign*wfci, '-', lw=2, alpha=0.8, color=color0)
        ax1.fill_between(rp_fine_grid, Ei+scale_wfc*sign*wfci, Ei, color=color0, alpha=0.4)

    for i, (Ei, wfci) in enumerate(zip(Evib_LES[:NStates_show], wfc_LES[:NStates_show])):
        sign = 1 if np.abs(np.max(wfci)) > np.abs(np.min(wfci)) else -1
        ax1.plot(rp_fine_grid, Ei+scale_wfc*sign*wfci, '-', lw=2, alpha=0.8, color=color1)
        ax1.fill_between(rp_fine_grid, Ei+scale_wfc*sign*wfci, Ei, color=color1, alpha=0.4)

    # ax2, LEPT
    ax2.plot(rp_fine_grid, GSProtonPot(rp_fine_grid), '-', lw=2, color=color0)
    #ax2.plot(rp_fine_grid, LESProtonPot(rp_fine_grid), '-', lw=2, color=color1, alpha=0.3)
    ax2.plot(rp_fine_grid, LEPTProtonPot(rp_fine_grid), '-', lw=2, color=color2, label='LEPT')
    #ax2.plot(rp_fine_grid, CSSProtonPot(rp_fine_grid), '-', lw=2, color=color3, alpha=0.3)

    for i, (Ei, wfci) in enumerate(zip(Evib_GS[:NStates_show], wfc_GS[:NStates_show])):
        sign = 1 if np.abs(np.max(wfci)) > np.abs(np.min(wfci)) else -1
        ax2.plot(rp_fine_grid, Ei+scale_wfc*sign*wfci, '-', lw=2, alpha=0.8, color=color0)
        ax2.fill_between(rp_fine_grid, Ei+scale_wfc*sign*wfci, Ei, color=color0, alpha=0.4)

    for i, (Ei, wfci) in enumerate(zip(Evib_LEPT[:NStates_show], wfc_LEPT[:NStates_show])):
        sign = 1 if np.abs(np.max(wfci)) > np.abs(np.min(wfci)) else -1
        ax2.plot(rp_fine_grid, Ei+scale_wfc*sign*wfci, '-', lw=2, alpha=0.8, color=color2)
        ax2.fill_between(rp_fine_grid, Ei+scale_wfc*sign*wfci, Ei, color=color2, alpha=0.4)

    # ax3, CSS
    ax3.plot(rp_fine_grid, GSProtonPot(rp_fine_grid), '-', lw=2, color=color0)
    #ax3.plot(rp_fine_grid, LESProtonPot(rp_fine_grid), '-', lw=2, color=color1, alpha=0.3)
    #ax3.plot(rp_fine_grid, LEPTProtonPot(rp_fine_grid), '-', lw=2, color=color2, alpha=0.3)
    ax3.plot(rp_fine_grid, CSSProtonPot(rp_fine_grid), '-', lw=2, color=color3, label='CSS')

    for i, (Ei, wfci) in enumerate(zip(Evib_GS[:NStates_show], wfc_GS[:NStates_show])):
        sign = 1 if np.abs(np.max(wfci)) > np.abs(np.min(wfci)) else -1
        ax3.plot(rp_fine_grid, Ei+scale_wfc*sign*wfci, '-', lw=2, alpha=0.8, color=color0)
        ax3.fill_between(rp_fine_grid, Ei+scale_wfc*sign*wfci, Ei, color=color0, alpha=0.4)

    for i, (Ei, wfci) in enumerate(zip(Evib_CSS[:NStates_show], wfc_CSS[:NStates_show])):
        sign = 1 if np.abs(np.max(wfci)) > np.abs(np.min(wfci)) else -1
        ax3.plot(rp_fine_grid, Ei+scale_wfc*sign*wfci, '-', lw=2, alpha=0.8, color=color3)
        ax3.fill_between(rp_fine_grid, Ei+scale_wfc*sign*wfci, Ei, color=color3, alpha=0.4)

    ax1.set_ylabel(r'$E$ / eV', fontsize=20)
    for ax in [ax1, ax2, ax3]:
        ax.legend(fontsize=18, frameon=False, loc=9)
        ax.set_xlim(-0.7,0.7)
        ax.set_ylim(-0.1,6.0)
        ax.set_xlabel(r'$r_{\rm p}\ /\ \rm\AA$',fontsize=20)
        #ax.set_xticks(np.arange(-0.6,0.8,0.2))
        ax.set_yticks(np.array([0,1,2,3,4,5,6])+Evib_GS[0], np.array([0,1,2,3,4,5,6]))
        ax.tick_params(labelsize=20)

    plt.tight_layout()
    plt.savefig('Proton_potentials+wfc.png', dpi=300)


# read geometry and define parameters for the calculation
atoms = read('snapshot.xyz')

proton_index = 1
Donor_indices = range(27,51)
Acceptor_indices = [0,1,2,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26]

nt = 8
nstates_tddft = 6
functional = 'wB97XD'
basis = '6-31G**'
n_proton_grid = 20

system = Auto1DFGH(atoms, proton_index, nt, nstates_tddft, functional, basis, n_proton_grid, Donor_indices, Acceptor_indices)
system.optimize_proton_positions(pyN_index=2, pyC4_index=18, NH_length=1.08, fmax=0.01, max_iter_opt=100)
system.run_tddft()
system.read_adiabatic_energies()
system.get_reference_transition_dipole()
system.diabatization()
system.diabatization_rp0()
system.read_electronic_couplings_rp0()
system.read_diabatic_energies_and_electronic_couplings()
system.run_FGH(FGH_NStates=5, plot=True, NStates_show=5, bspline_s=5e-3)
