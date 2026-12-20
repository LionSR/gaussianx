"""Study pairs and the transitions between their figures in the illustrated articles."""

RELATED: dict[str, tuple[str, str]] = {
    "phonon": (
        "cylinder",
        "Hopping along a cylinder reveals how carrying that distortion affects the electron’s motion.",
    ),
    "bose-polaron": (
        "droplet",
        "A cloud of dipolar atoms can even hold itself together without an impurity at its center.",
    ),
    "fermi-polaron": (
        "bose-polaron",
        "A Bose gas changes the binding problem because many bath atoms can occupy the same orbital.",
    ),
    "ramsey": (
        "open",
        "A fading Ramsey signal measures lost coherence, while photon emission can remove an atom’s excitation.",
    ),
    "charge-order": (
        "hubbard",
        "Counting singly occupied sites in the Hubbard model isolates the local effect of repulsion without phonons.",
    ),
    "thermal-pairing": (
        "binding",
        "With just two fermions on the lattice, we can measure the energy needed to break an isolated pair.",
    ),
    "trapped-ions": (
        "spins",
        "In a spin glass, competing bonds make a single domain wall a poor measure of order.",
    ),
    "rabi": (
        "trapped-ions",
        "Coupling spin to motion also shapes the equilibrium spin pattern along a much longer ion chain.",
    ),
    "nonuniform-dicke": (
        "rabi",
        "In a two-ion Rabi–Hubbard chain, we can follow a single spin as we vary its coupling to motion.",
    ),
    "dicke": (
        "rabi",
        "In trapped ions, a quantized vibration can take the place of the cavity’s light mode.",
    ),
    "polariton": (
        "dicke",
        "Many spins sharing one mode show the opposite side of strong coupling, where the cavity fills with photons.",
    ),
    "cylinder": (
        "hybrid",
        "On a two-leg ladder, we can keep the coupling fixed and vary how much entanglement the electronic state can carry.",
    ),
    "bose-hubbard": (
        "gauge",
        "A related threshold controls whether a gauge field can create a pair of opposite charges.",
    ),
    "droplet": (
        "squeezing",
        "One squeezed mode dominates the dilute phase, and a single oscillator shows what squeezing does to its fluctuations.",
    ),
    "hubbard": (
        "symmetry",
        "Once repulsion favors single occupancy, the energy also depends on how neighboring spins line up.",
    ),
    "binding": (
        "fermi-polaron",
        "For an impurity in a Fermi sea, filled orbitals restrict the momenta available to its binding partner.",
    ),
    "dispersion": (
        "spectrum",
        "In a Bose–Hubbard chain, a second curve marks the lowest energy available to a pair at each momentum.",
    ),
    "rydberg": (
        "ramsey",
        "In a Fermi gas, scattering also affects how long an impurity spin keeps its phase.",
    ),
    "kondo": (
        "screening",
        "Correlations between the impurity and successive sites reveal where the compensating spin lies.",
    ),
    "structured-bath": (
        "open",
        "A featureless bath gives the exponential law that the structured lattice breaks, and the emitted photons can then be counted one by one.",
    ),
    "cavity-kondo": (
        "dicke",
        "A cavity can reshape a screening cloud, and a collection of spins can in turn change the light inside.",
    ),
    "decoupling": (
        "cavity",
        "Photon numbers depend on the frame, and photon parity is one of the few cavity observables we can read out directly.",
    ),
    "bound-state": (
        "bose-polaron",
        "In a continuum Bose gas the impurity is mobile and attracts many bath atoms through a contact potential instead of exchanging excitations with them.",
    ),
    "waveguide": (
        "open",
        "Without a band gap nothing holds the photon back, and the atom loses its excitation at a constant rate.",
    ),
    "ferroelectric": (
        "dicke",
        "With many spins in place of a lattice vibration, the light itself can acquire a static field.",
    ),
    "screening": (
        "cavity-kondo",
        "Coupling the electrons to a cavity offers another way to tune the cloud at fixed exchange.",
    ),
    "junction": (
        "phonon",
        "On a lattice, the vibrations excited by an electron also have a spatial profile.",
    ),
    "josephson": (
        "thermal-pairing",
        "The oscillating current relies on collective order among many pairs, which we can track as a lattice warms.",
    ),
    "gauge": (
        "kondo",
        "Screening can also act on a magnetic moment, with nearby electrons supplying the compensating spin.",
    ),
    "spins": (
        "entanglement",
        "An average over pairs of spins leaves open how much quantum information two large groups share.",
    ),
    "fermions": (
        "geometry",
        "A fixed mean energy is an optimization constraint here and a conservation law for evolution under a constant Hamiltonian.",
    ),
    "symmetry": (
        "ground",
        "On eight sites, exact diagonalization gives a direct measure of the energy still missing from a determinant expansion.",
    ),
    "superposition": (
        "interference",
        "A coherent superposition and a statistical mixture of the same two packets can have identical mean positions.",
    ),
    "bosonic-code": (
        "dressing",
        "A single electron can split an oscillator’s position distribution into separate peaks even without a grid code.",
    ),
    "cavity": (
        "wigner",
        "A single photon and an equal mixture of zero and two photons have the same mean and opposite parities.",
    ),
    "trajectories": (
        "cavity",
        "Without the measurement record, one cavity settles into a mixed state with a steady mean photon number.",
    ),
    "geometry": (
        "tdvp",
        "The position of the two-mode system lets us check the Lagrangian trajectory against exact evolution.",
    ),
    "instability": (
        "squeezing",
        "Each unstable mode on its own is a squeezed oscillator, whose fluctuations stretch along one direction.",
    ),
    "phase-space": (
        "josephson",
        "Relative phase can also drive a measurable current across a weak link between superconductors.",
    ),
    "purification": (
        "chiral",
        "In a two-dimensional tensor network, the auxiliary modes along a cut form a chain of their own.",
    ),
    "confinement": (
        "gauge",
        "In one dimension the same question becomes how much energy a string of electric flux costs before a pair of charges breaks it.",
    ),
    "chiral": (
        "dispersion",
        "Edge hopping sets an energy for each momentum, a relation we can also examine for excitations on a Hubbard lattice.",
    ),
    "ground": (
        "fermions",
        "Two trial states can have the same mean energy and very different spreads of measured energies.",
    ),
    "thermal": (
        "purification",
        "Keeping just two sites of a ring in its ground state can also give a mixed state, even at zero temperature.",
    ),
    "quench": (
        "rydberg",
        "An external field sets the period of an isolated spin, while interactions can set the pace in a gas.",
    ),
    "open": (
        "cavity",
        "A cavity holding one photon obeys the same decay law unless a drive supplies more light.",
    ),
    "spectrum": (
        "bose-hubbard",
        "With weaker repulsion, part of the branch enters the continuum of pairs, opening a decay channel.",
    ),
    "entanglement": (
        "thermal",
        "At finite temperature the whole system can carry entropy even before we divide it into parts.",
    ),
    "squeezing": (
        "bosonic-code",
        "Narrow packets placed at regular intervals let a single oscillator encode a qubit.",
    ),
    "dressing": (
        "junction",
        "In a molecular junction, shifting the oscillator’s equilibrium position changes the energy needed to add an electron.",
    ),
    "interference": (
        "phase-space",
        "The phase difference that produces a dark fringe can also come from rotating a fermionic state.",
    ),
    "wigner": (
        "superposition",
        "A closed Kerr oscillator preserves photon parity even as its wave packet changes shape.",
    ),
    "hybrid": (
        "charge-order",
        "A smaller cluster lets GaussianX diagonalize the electronic Hamiltonian and compare two competing kinds of order.",
    ),
    "tdvp": (
        "quench",
        "A spin in a constant field offers a simple timing check because its precession period is known exactly.",
    ),
}
