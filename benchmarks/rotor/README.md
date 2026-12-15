# One U(1) plaquette: an NCP trial state

Run from the new package root (JAX and NumPy):

~~~sh
PYTHONPATH=src python -B benchmarks/rotor/plaquette.py
~~~

Take an isolated square without charges. Gauss's law leaves one oriented
flux $L=-i\partial_\theta$ on all four links, each contributing $g^2 L^2/2$.
In lattice units ($\hbar=a=1$, dimensionless coupling), the Hamiltonian is

$$
H = 2g^2 L^2 + \frac{1-\cos\theta}{g^2}.
$$

Thus the inertia in $L^2/(2I)$ is $1/(4g^2)$, not $4g^2$. The script uses
$g^2=0.5$ and retains the constant in the magnetic term.

Push a uniform angle $z$ through $\theta=F_s(z)$ with
$\tan(\theta/2)=e^s\tan(z/2)$. With normalized Haar measure
$d\theta/(2\pi)$, the inverse Jacobian gives **probability density**
$p_s=1/(\cosh s+\sinh s\cos\theta)$. The real trial **amplitude** is
$\psi_s=\sqrt{p_s}$. The script averages $\psi_s^2$, $2g^2|\psi_s'|^2$
and $(1-\cos\theta)\psi_s^2/g^2$ on 256 periodic nodes, differentiating
with JAX. No endpoint is counted twice.

**Analytic check.** The density is the Poisson kernel with first cosine
moment $-\tanh(s/2)$. Also $\partial_\theta\log\psi_s=\sinh(s)\sin(z)/2$,
so averaging its square over uniform $z$ gives $\langle L^2\rangle=\sinh^2(s)/8$.
The script checks unit norm and both terms separately:

$$
E_{\mathrm{trial}}(s)=\frac{g^2}{4}\sinh^2 s+\frac{1+\tanh(s/2)}{g^2}.
$$

At $s=-\log 3$ the state concentrates near zero: the energy drops from
$2$ at identity to $2/9+1=11/9$. Reversing the sign gives $29/9$.
These are trial energies, not exact ground-state energies.
