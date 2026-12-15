# FlowNGS examples

From the repository root with Python 3.14 and the core package installed:

```sh
uv pip install -e .
.venv/bin/python -B examples/oscillator.py
.venv/bin/python -B examples/hubbard.py
.venv/bin/python -B examples/moving_frame.py
```

- [Oscillator](oscillator.py): The Gaussian ground state gives ⟨x²⟩ = 0.1666666667, matching the analytic value; the script also checks the ground-state energy of 0.75.
- [Hubbard dimer](hubbard.py): The bonding Slater determinant gives energy −1.250000 and near-zero projected speed squared (3.08e−33), but variance 0.562500 entirely from doubles, showing that a stationary determinant need not be an eigenstate.
- [Moving frame](moving_frame.py): The connected position–occupation correlation rises from 0.000000 to 0.200000 while entropy stays at 2.079442, checking that a conditional displacement creates correlations without changing entropy.
