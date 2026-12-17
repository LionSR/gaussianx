# One U(1) plaquette: an NCP trial state

- **Target:** Single-plaquette $U(1)$ lattice gauge theory without charges at $g^2 = 0.5$, validating a one-parameter non-compact-to-periodic (NCP) pushforward trial state on $S^1$.
- **Main result:** Periodic 256-node quadrature with JAX differentiation matches the closed-form trial energy $E_{\mathrm{trial}}(s) = (g^2/4)\sinh^2 s + (1 + \tanh(s/2))/g^2$ term by term; at $s = -\log 3$, the variational energy drops from $2$ (uniform state, $s = 0$) to $2/9 + 1 = 11/9$ (and rises to $29/9$ at $s = +\log 3$).
- **Run** from the repository root (requires JAX and NumPy):

~~~sh
PYTHONPATH=src python -B benchmarks/rotor/plaquette.py
~~~

## Hamiltonian and trial state

On an isolated square plaquette without charges, Gauss's law leaves one oriented electric flux $L = -i\partial_\theta$ shared across all four links, each contributing $g^2 L^2 / 2$. In lattice units ($\hbar = a = 1$, dimensionless coupling), the Hamiltonian is

$$
H = 2g^2 L^2 + \frac{1-\cos\theta}{g^2}.
$$

Matching $2g^2 L^2$ to $L^2 / (2I)$ fixes the moment of inertia at $I = 1/(4g^2)$. The script sets $g^2 = 0.5$ and retains the additive constant in the magnetic term.

Pushing a uniform angle $z$ through $\theta = F_s(z)$ with $\tan(\theta/2) = e^s \tan(z/2)$ yields, under the normalized Haar measure $d\theta/(2\pi)$, the inverse-Jacobian **probability density** $p_s(\theta) = 1/(\cosh s + \sinh s \cos\theta)$ and real trial **amplitude** $\psi_s(\theta) = \sqrt{p_s(\theta)}$. The script averages $\psi_s^2$, $2g^2|\psi_s'|^2$, and $(1 - \cos\theta)\psi_s^2/g^2$ over 256 periodic quadrature nodes on $[0, 2\pi)$ without repeating endpoints, computing $\psi_s'$ with JAX automatic differentiation.

## Analytic check

The density $p_s$ is the Poisson kernel on $S^1$ with first cosine moment $\langle \cos\theta\rangle = -\tanh(s/2)$. Because $\partial_\theta \log\psi_s = \sinh(s)\sin(z)/2$, averaging its square over uniform $z$ gives $\langle L^2\rangle = \sinh^2(s)/8$. The script verifies unit norm and checks the electric and magnetic energies separately against

$$
E_{\mathrm{trial}}(s)=\frac{g^2}{4}\sinh^2 s+\frac{1+\tanh(s/2)}{g^2}.
$$

At $s = -\log 3$, the wavefunction concentrates near $\theta = 0$ and the trial energy drops from $2$ at the identity ($s = 0$) to $2/9 + 1 = 11/9$; reversing the sign to $s = +\log 3$ yields $29/9$. Both values are variational upper bounds within the single-parameter NCP ansatz.
