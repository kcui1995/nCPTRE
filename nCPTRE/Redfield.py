import numpy as np
from scipy.interpolate import interp1d
from nCPTRE.BCFCalculator import discrete_fourier_transform, reverse_discrete_fourier_transform

class RedfieldLiouvillian(object):
    def __init__(self, nstates, diabatic_Hamiltonian, t_bcf, bcf, real_hft=False, save_bcf_hft=False, read_bcf_hft=False, filename='bcf_hft_dense_omega'):
        """
        nstates (int): number of states in the Hilbert space
        diabatic_Hamiltonian (2d array): system Hamiltonian in the diabatic basis
        t_bcf (1d array): time series for bath correlation function
        bcf (5d array): bath correlation function, its shape is ntimesteps, nstates, nstates, nstates, nstates
        """
        self.nstates = nstates
        self.diabatic_Hamiltonian = diabatic_Hamiltonian
        self.t_bcf = t_bcf
        self.bcf = bcf
        self.real_hft = real_hft

        self.save_bcf_hft = save_bcf_hft
        self.read_bcf_hft = read_bcf_hft
        self.filename = filename

        self.diagonalize_diabatic_Hamiltonian()
        self.calc_Redfield_tensor()

    def diagonalize_diabatic_Hamiltonian(self):
        """
        Diagonalize the diabatic Hamiltonian to get the adiabatic energies
        and the unitary matrix C converting diabatic and adiabatic representations
            A_ad = C * A_dia * C.T ;   A_dia = C.T * A_dia * C
        Also get the "adiabatic energy gap matrix" omega which is defined as omega[a,b] = E_a - E_b where a,b labels adiabatic states
        """
        eigvals, eigvecs = np.linalg.eigh(self.diabatic_Hamiltonian)
        self.adiabatic_Hamiltonian = np.diag(eigvals)
        self.C = eigvecs.T

        # define adiabatic energy gap matrix
        self.adiabatic_energy_gap = eigvals[:, np.newaxis] - eigvals[np.newaxis, :]
        self.adiabatic_energy_gap_Liouville_space = self.adiabatic_energy_gap.reshape(-1)

    def calc_system_operators(self):
        # define a rank-4 tensor representing the system operators S_ab^mn
        # the first two indices are m,n, which label the diabatic states
        # the last two indices are a,b, which label adiabatic states

        self.system_operators = np.einsum('am,bn->mnab', self.C, self.C)

    def half_fourier_transformation(self):
        # calculate the half Fourier transformation of the bath correlation function G[m,n,m'n'](omega)
        # In Redfield theory, we don't need G at every omega value, but only at the adiabatic energy gaps G[m,n,m',n'](omega[a,b])
        # create a rank-6 tensor to store this quantity

        # However, in certain cases, we need to propagate the dynamics multiple times with only changes in the system Hamiltonian
        # e.g., with shifted the energies of the states
        # In these cases, it would be beneficial to store the calculated G[m,n,m'n'](omega) on a dense frequency grid to avoid repetitive calculation

        if self.read_bcf_hft == True:
            data = np.load(f'{self.filename:s}.npy')
            dens_omega = data[:,0]
            bcf_hft_dens_omega = data[:,1:].reshape(data.shape[0], self.nstates, self.nstates, self.nstates, self.nstates)

        else:
            # make sure the time series starts from 0
            assert self.t_bcf[0] == 0
            dt = self.t_bcf[1]-self.t_bcf[0]
            ntimesteps = len(self.t_bcf)
            dens_omega_positive = np.arange(ntimesteps//2)/(ntimesteps*dt)*2*np.pi
            dens_omega = np.concatenate([-dens_omega_positive[::-1], dens_omega_positive[1:]], axis=0)

            bcf_hft_dens_omega = np.zeros((len(dens_omega), self.nstates, self.nstates, self.nstates, self.nstates), dtype=complex)
            for m in range(self.nstates):
                for n in range(self.nstates):
                    for r in range(self.nstates):
                        for s in range(self.nstates):                            
                            bcf_hft_dens_omega[:,m,n,r,s] = discrete_fourier_transform(self.bcf[:,m,n,r,s], self.t_bcf, dens_omega)

            if self.save_bcf_hft == True:
                np.save(f'{self.filename:s}.npy', np.column_stack((dens_omega, bcf_hft_dens_omega.reshape(len(dens_omega),-1))))

        omega = self.adiabatic_energy_gap_Liouville_space
        self.bcf_hft = np.zeros((self.nstates, self.nstates, self.nstates, self.nstates, len(omega)), dtype=complex)
        for m in range(self.nstates):
            for n in range(self.nstates):
                for r in range(self.nstates):
                    for s in range(self.nstates):   
                        bcf_hft_re_func = interp1d(dens_omega, bcf_hft_dens_omega[:,m,n,r,s].real, fill_value='extrapolate')
                        bcf_hft_im_func = interp1d(dens_omega, bcf_hft_dens_omega[:,m,n,r,s].imag, fill_value='extrapolate')
                        self.bcf_hft[m,n,r,s] = bcf_hft_re_func(omega) + 1j*bcf_hft_im_func(omega)

        self.bcf_hft = self.bcf_hft.reshape((self.nstates, self.nstates, self.nstates, self.nstates, self.nstates, self.nstates))

        if self.real_hft:
            self.bcf_hft = self.bcf_hft.real

    def calc_Redfield_tensor(self):
        self.calc_system_operators()
        self.half_fourier_transformation()

        delta = np.eye(self.nstates)
        dumping_matrix_tmp = np.einsum('rscd,mnrsdc->mncd', self.system_operators, self.bcf_hft)
        dumping_matrix = np.einsum('mnab,mncd->abcd', self.system_operators, dumping_matrix_tmp)

        contracted_Gamma = np.einsum('aeec->ac', dumping_matrix)

        term1 = -np.einsum('bd,ac->abcd', delta, contracted_Gamma)
        term2 = -np.einsum('ac,bd->abcd', delta, contracted_Gamma.conjugate())
        term3 = np.einsum('dbac->abcd', dumping_matrix)
        term4 = np.einsum('cabd->abcd', dumping_matrix).conjugate()

        self.Redfield = term1 + term2 + term3 + term4

        # convert to Liouville space
        self.Redfield_Liouville_space = self.Redfield.reshape(self.nstates**2, self.nstates**2)

    def __call__(self, t, rho):
        # input density matrix should be in Liouville space
        return -1j*rho*self.adiabatic_energy_gap_Liouville_space + np.matmul(self.Redfield_Liouville_space, rho)


def calc_population_flux(nstates, traj_rho_adiabatic, C, system_H, bcf_hft):
    """
    This post-analysis function calculates the population flux between each pair of states in the system
    along a trajectory for the reduced density matrix from a Redfield dynamics simulation
    """
    ntimesteps = traj_rho_adiabatic.shape[0]
    population_flux = np.zeros((ntimesteps, nstates, nstates))

    # construct the S_ab^(mn) tensor
    S_mnab = np.einsum('am,bn->mnab', C, C)
    # construct two temperate tensors for the later calculation of contribution of H_SB to the flux
    X1_tmp = np.einsum('mnklcb,mnab,klbc->mnac', bcf_hft, S_mnab, S_mnab)
    X2_tmp = np.einsum('nmlkab,klab,mnbc->mnac', bcf_hft.conj(), S_mnab, S_mnab)
    X_tmp = X1_tmp - X2_tmp

    for i,rho_adiabatic_t in enumerate(traj_rho_adiabatic):
        # calculate the contribution of H_S to the population flux
        im_rho_diabatic_t = np.matmul(np.matmul(C.T, rho_adiabatic_t), C).imag
        population_flux[i] = -2*system_H*im_rho_diabatic_t
        
        # calculate the contribution of non-diagonal H_SB to the population flux
        population_flux[i] -= 2*np.einsum('mnac,ca->mn', X_tmp, rho_adiabatic_t).real

    # population_flux[m,n] is \dot{P}_{n->m}
    # the first index is the final state the second index is the initial state

    return population_flux
