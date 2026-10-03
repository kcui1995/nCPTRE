# nCPTRE
Python code for the non-Condon partially polaron transformed Redfield equation dynamics simulation

## Installation 
To use the `nCPTRE` module, simply download the code and add the parent folder to your `$PYTHONPATH` variable.
For example
```bash
export PYTHONPATH="[YOUR_INSTALLATION_PATH]/nCPTRE-main":$PYTHONPATH
```

To use the python scripts in the `scripts` folder for generating input data, you must have the [atomic simulation environment (ASE)](https://ase-lib.org/about.html) and the [pyPCET](https://github.com/shsgroup/pyPCET) installed. 

The file `qchem.py` in the `scripts` folder is a locally modified version of the original ASE implementation that interfaces Q-Chem with ASE. These modifications enable running CIS and diabatization calculations in Q-Chem through ASE. The users can directly import it from this module, or replace the file at `[YOUR_ASE_INSTALLATION_PATH]/ase/calculators/qchem.py` with this version. 

## Documentation

<div align="center">
  <img src="./work_flow.png" alt="Workflow for the dynamics simulation" width="700">
</div>
