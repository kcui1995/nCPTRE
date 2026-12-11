# nCPTRE
Python code for the non-Condon partially polaron transformed Redfield equation dynamics simulation

## Installation 
To use the `nCPTRE` module, simply download the code and add the parent folder to your `$PYTHONPATH` variable.
For example
```bash
export PYTHONPATH="[YOUR_INSTALLATION_PATH]/nCPTRE":$PYTHONPATH
```

To use the python scripts in the `scripts` folder for generating input data, you must have the [atomic simulation environment (ASE)](https://ase-lib.org/about.html) and the [pyPCET](https://github.com/shsgroup/pyPCET) installed. 

The file `qchem.py` in the `scripts` folder is a locally modified version of the original ASE implementation that interfaces Q-Chem with ASE. These modifications enable running CIS and diabatization calculations in Q-Chem through ASE. The users can directly import it from this module, or replace the file at `[YOUR_ASE_INSTALLATION_PATH]/ase/calculators/qchem.py` with this version. 

## Documentation

<div align="center">
  <img src="./work_flow.png" alt="Workflow for the dynamics simulation" width="600">
</div>

The figure above shows a typical work flow for a non-Condon partially polaron transformed Redfield equation dynamics simulation. The `nCPTRE` module provides the functionality for spectral density and bath correlation function calculations, Redfield equation simulations, and post-analysis of observable expectation values and population fluxes (green, blue, and purple boxes in the figure). The scripts in the `scripts` folder can be used to perform the calculations in the red box, but they are specifically designed for photoinduced proton-coupled electron and energy transfer processes in the triad (see Ref. 1). 

### I. Calculate the bath correlation function and transformed system Hamiltonian

In `nCPTRE.BCFCalculator` we define two classes for calculating the bath correlation function and transformed system Hamiltonian, `BCFCalculatorLinear` and `BCFCalculatorExp`, which assume that the off-diagonal system-bath coupling is linear and exponential, respectively. The usage of the two classes are the same. The input quantities needed are

1. `timesteps` (1darray): time points corresponding to the snapshots sampled from the classical MD or BOMD simulation.
2. `system_Hamiltonian` (3darray): system Hamiltonian calculated for the MD snapshots at the specified time points. The first dimension corresponds to the time and the last two dimensions correspond to the Hamiltonian matrix in the diabatic basis.
3. `weighting_function` (callable): weighting function used for partial polaron transformation, which is a callable function that takes exactly one parameter. By default, `weighting_function = lambda x: 0`, and the polaron transformation will not be applied.
4. `Condon_approx` (bool): whether to involke the Condon approximation, i.e., whether to include the off-diagaonal system-bath coupling in the calculations. Default=False.

> [!NOTE]
> This code uses atomic units for all calculations. All default values and physical equations in the code are given in a.u..


```python
from nCPTRE.BCFCalculator import BCFCalculatorLinear
from nCPTRE.BCFCalculator import WeightingFunction

eV2Ha = 1/27.2114
Ha2eV = 27.2114
au2ps = 2.418884326e-17*1e12 #covert atomic unit of time to ps
eV2wn = 8065.73
wn2Ha = 1/eV2wn/Ha2eV

# load the data from file and convert to atomic unit
system_Hamiltonian = np.load('Hamiltonian.npy')/Ha2eV
timesteps = np.load('timesteps.npy')/au2ps

# define the weighting function for partial polaron transformation
# W(omega) = 1-np.exp(-(omega/omega_c)**exponent)
weighting_function = WeightingFunction(omega_c=200*wn2Ha, exponent=2)

system = BCFCalculatorLinear(timesteps, system_Hamiltonian, weighting_function, Condon_approx=False)
```

The classical bath correlation function, spectral density, transformed system Hamiltonian, and quantum bath correlation function in polaron frame can be calculated using the following functions. 
```python
gamma = 20/2/np.pi*wn2Ha # in a.u., corresponds to broading of the spectral density by 20 cm^-1
kBT = 6.64e-3/Ha2eV # in a.u., T = 77K

t, cf = system.calc_classical_bath_correlation_function(droplast=250)
freq, spectral_density = system.calc_spectral_density_DFT(kBT=kBT, damping=True, gamma=gamma)
spectral_density = system.cleanup_spectral_density(last=100, lowpass=350)

system_H = system.calc_transformed_system_Hamiltonian(kBT=kBT)
bcf = system.calc_transformed_bath_correlation_function_DFT(kBT)
```
A few notes to these lines of code: 
1. The `droplast` parameter in the `calc_classical_bath_correlation_function` function drops the last few entries in the calculated correlation function, because of limited sampling at long time. 
2. When calculating the spectral density, we applied a damping function `damping_func = np.exp(-gamma*t)` to generate a smooth spectrum. The simulation is insensitive the value of `gamma`.
3. The `cleanup_spectral_density` function removes a linear baseline from the calculated spectral density and applies a low-pass filter by setting spectral density values with indices greater than `lowpass` to zero, thereby removing high-frequency signals.
4. These functions automatically save the calculated quantities to `.npy` files. These quantities can be read from file to avoid repetitive calculations. For example (note that the syntax to read the transformed bath correlation function differs from that used for a direct calculation), 
```python
t, cf = system.calc_classical_bath_correlation_function(read=True, filename='xxx')
freq, spectral_density = system.calc_spectral_density_DFT(read=True, filename='xxx')
t, bcf = system.calc_transformed_bath_correlation_function_DFT(read=True, filename='xxx')
```
5. Because the system Hamiltonian is symmetric, we only store the upper triangular matrix of the Hamiltonian. One can convert it back to a normal matrix via
```python
from nCPTRE.BCFCalculator import triu2symmetric
system_H = triu2symmetric(system_H, system.nstates)
```

### II. Redfield equation dynamics simulation

The `RedfieldLiouvillian` class constructs the Liouvillian superoperator for Redfield equation simulations. It takes the following parameters as input
1. `nstates` (int): total number of states in the system
2. `system_H` (2darray): system Hamiltonian in diabatic basis, with shape (nstates,nstates)
3. `t_bcf` (1darray): time points at which the bath correlation function bcf is evaluated
4. `bcf` (5darray): bath correlation function evaluated at the specified time points. The first dimension corresponds to the time, and last four dimensions correspond to the four-indexed bath correlation function. Its shape is (ntimesteps, nstates, nstates, nstates, nstates). 
5. `real_hft` (bool): If set to true, only keep the real part of the calculated half Fourier transformation of the bath correlation function. Default=False. 

```python
from nCPTRE.Redfield import RedfieldLiouvillian

L = RedfieldLiouvillian(nstates, system_H, t, bcf, real_hft=False)

# save the rotation matrix between diabatic and adiabatic basis and the half Fourier transformation of bcf for post-analysis
C = L.C
np.save('C_mat.npy', C)
np.save('bcf_hft.npy', L.bcf_hft)
```

After setting the initial reduced density matrix of the system in the adiabatic basis, `initial_rho_adiabatic`, the Redfield dynamics simulation can be performed using the following codes. 
```python
from nCPTRE.integrator import RK4_propagator

# convert the initial reduced density matrix to Liouville space
init_rho_ad_Liouville = initial_rho_adiabatic.reshape(nstates*nstates)

dt = 0.5    # in a.u.
nsteps = 80000
traj = RK4_propagator(init_rho_ad_Liouville, L, dt=dt, nsteps=nsteps)

# save the trajectory
t_dyn = dt*np.arange(nsteps)
np.save('traj.npy', np.column_stack((t_dyn, traj.reshape(nsteps, -1))))
```

### III. Post-analysis
#### Expectation value of observable

The `ExpectationValuePrep` class in `nCPTRE.expectation` generates the quantities needed to calculate the expectation value of a general observable in the polaron frame using the framework introduced in Ref. 1. `ExpectationValuePrep` is a subclass of `BCFCalculatorLinear` and integrates the tools to calculate the bath averaged obervable operator in polaron frame in the diabacit basis perturbatively with respect to the system-bath coupling with Markov approximation. We assume the operator linearly depends on the bath coordinates. 

In addition to the input quantities needed to setup a `BCFCalculatorLinear` object, two other input quantities are needed:
1. `observable` (3darray): matrix representation of the obserbale in the diabatic basis calculated at the given time steps where the system Hamiltonian is calculated. It has the same shape as the `system_Hamiltonian` used for initializing `BCFCalculatorLinear`.
2. `observable_name` (string): name of the observable, which will be used to set filenames to save calculated quantities. 

> [!NOTE]
> This class can only be used when `Condon_approx = False` is set in dynamics simulation. Otherwise, the underlying assumptions are incompatible. When initializing, the `timesteps`, `system_Hamiltonian`, and `weighting_function` parameters must be the same as the ones used in the dynamics simulation. 


Using the proton position as an example, 
```python
from nCPTRE.expectation import ExpectationValuePrep 
from nCPTRE.BCFCalculator import WeightingFunction

eV2Ha = 1/27.2114
Ha2eV = 27.2114
au2ps = 2.418884326e-17*1e12 #covert atomic unit of time to ps
eV2wn = 8065.73
wn2Ha = 1/eV2wn/Ha2eV
Bohr2A = 0.529177

# load the data from file and convert to atomic unit
system_Hamiltonian = np.load('Hamiltonian.npy')/Ha2eV
proton_position = np.load('proton_pos_mat.npy')/Bohr2A
timesteps = np.load('timesteps.npy')/au2ps

# define the weighting function
# must be the same as the one used in dynamics simulation
weighting_function = WeightingFunction(omega_c=200*wn2Ha, exponent=2)

system = ExpectationValuePrep(timesteps, system_Hamiltonian, proton_position, weighting_function, observable_name='rp')
```

In the current version we only implemented the zeroth order expression for the observable expectation value calculation. The needed quantity is the bath-averaged observable matrix in the dibatic basis. It can be calculated using the following codes:
```python
# observable calculation also needs the spectral density
# since it has already been calculated during the dynamics, read it from file
freq, spectral_density = system.calc_spectral_density_DFT(read=True, filename='spectral_density_clean')

# calculate the generalized "spectral density" for the observable
t_obs_cf, obs_cf = system.calc_observable_correlation_function(droplast=250)
freq_obs_J, obs_spectral_density = system.calc_observable_spectral_density_DFT(kBT=kBT, damping=True, gamma=gamma)
obs_spectral_density = system.cleanup_observable_spectral_density(last=100, lowpass=350)

rp_mat = system.calc_zeroth_order_bath_averaged_observable(kBT=kBT)
```
Similar to the system_Hamiltonian, the observable matrix is symmetric and only the upper triangular part is stored. One can convert it back to a normal matrix via
```python
from nCPTRE.BCFCalculator import triu2symmetric
rp_mat = triu2symmetric(rp_mat, system.nstates)
```

The time-dependent expectation value of the observable can then be calculated along the saved trajectory of the reduced density matrix obtained from the Redfield dynamics simulation.
```python
# read the trajectory and the rotation matrix between the diabatic and adiabatic basis
data_tmp = np.load('traj.npy')
t_dyn = data_tmp[:,0].real
traj = data_tmp[:,1:].reshape((len(t_dyn),nstates,nstates))
C = np.load('C_mat.npy')

# plot proton position expectation value 
rp_dyn = np.zeros(len(t_dyn))
for i,frame in enumerate(traj):
    rho_diabatic = np.matmul(np.matmul(C.T, frame), C)
    rp_dyn[i] = np.sum(np.diag(np.matmul(rho_diabatic, rp_mat))).real
```

#### Population flux

The post-analysis function `calc_population_flux` in `nCPTRE.Redfield` calculates the population flux between each pair of diabatic states in the system along a trajectory for the reduced density matrix from a Redfield dynamics simulation. It takes the following parameters, all of which are saved during the setup of the Redfield dynamics simulation:
1. `nstates` (int): total number of states in the system
2. `traj_rho_adiabatic` (3darray): a trajectory for the reduced density matrix from a Redfield dynamics simulation, saved after running the Redfield dynamics
3. `C` (2darray): rotation matrix between diabatic and adiabatic basis, saved from `RedfieldLiouvillian.C`.
4. `system_H` (2darray): system Hamiltonian in diabatic basis, should be the same as the `system_H` used for setting up the `RedfieldLiouvillian` object.
5. `bcf_hft` (6darray): half Fourier transformation of bcf, saved from `RedfieldLiouvillian.bcf_hft`.

```python
from nCPTRE.Redfield import calc_population_flux

# load the required data from corresponding files
bcf_hft = np.load('bcf_hft.npy')
C = np.load('C_mat.npy')
data_tmp = np.load('traj.npy')
t_dyn = data_tmp[:,0].real
traj = data_tmp[:,1:].reshape((len(t_dyn),nstates,nstates))
system_H = np.load('system_Hamiltonian_shifted.npy')

population_flux = calc_population_flux(nstates, traj, C, system_H, bcf_hft)
```
The function returns a series of anti-symmetric matrices for each time step along the trajectory. `population_flux[t,m,n]` is the net population flux from state n to state m at time t. The first index is the final state the second index is the initial state. 

### Non-Markovian extension

The Redfield equation uses Markov approximation, which may become invalid when the system's dynamics is faster than the bath relaxation. Non-Markovian dynamics can be simulated using the Redfield theory with frozen mode (Redfield-FM) method, without changing the core `nCPTRE` code. The folder `Redfield-FM` contains scripts to perform the non-Markovian simulation. One should first run `prep_Redfield-FM.py` to calculate the spectral densities for frozen and non-frozen modes and the bath correlation functions, followed by running `sample_frozen_mode.py` to sample the coordinates of frozen modes from Wigner distribution. Then the dynamics can be simulated by running the `run_Redfield.py` script in the subfolders created in the previous step. Finally, the results should be averaged over the sampled frozen mode coordinates. 

> [!NOTE]
> Occasionally, for certain sampled frozen mode coordinates, the dynamics may not be stable (i.e., population of individual states becomes larger than 1 or smaller than 0, or movement of the proton position expectation value becomes unphysical). Such unstable instances should be excluded from the ensemble average. 

## Citation
If you used this code for your research, please cite the following paper: 
1. Cui, K.; Hammes-Schiffer, S.; Coherent Dynamics of Competing Photoinduced Proton-Coupled Electron and Energy Transfer. *J. Chem. Phys.* **2026**, In Press 
