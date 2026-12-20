export const systems = [
  {
    icon: "squeezing",
    system: "Weak interactions",
    routes: [
      ["Bosons", "BosonGaussian", "reference/gaussianx/vqs/#gaussianx.vqs.BosonGaussian"],
      [
        "Fermions",
        "FermionGaussian",
        "reference/gaussianx/vqs/#gaussianx.vqs.FermionGaussian",
        "Fermion chain",
        "user_guide/quickstart/",
      ],
      [
        "Uniform boson lattice",
        "BlochBosonGaussian",
        "reference/gaussianx/vqs/#gaussianx.vqs.BlochBosonGaussian",
        "Bose–Hubbard spectra",
        "benchmarks/bosonic_geometry/guaita_2019_bose_hubbard/#figure-2-excitation-spectra-in-1d-2d-and-3d",
      ],
    ],
  },
  {
    icon: "phonon",
    system: "Electrons and phonons",
    routes: [
      [
        "Lattice distortion",
        "WeylLangFirsov",
        "reference/gaussianx/transformations/#gaussianx.transformations.WeylLangFirsov",
      ],
      [
        "Strong electron correlations",
        "Gaussian phonons + an exact or MPS electron solver",
        "user_guide/ngsmps/",
      ],
    ],
  },
  {
    icon: "kondo",
    system: "Magnetic impurities",
    routes: [
      [
        "Parity is conserved",
        "Decouple the impurity spin",
        "benchmarks/impurities/ashida_2018_kondo/",
      ],
      [
        "One Gaussian falls short",
        "Superpose fermionic Gaussians",
        "benchmarks/lcgs/boutin_bauer_2021_impurity/",
      ],
    ],
  },
  {
    icon: "hubbard",
    system: "Repulsive Hubbard models",
    routes: [
      [
        "Restore a symmetry",
        "Project Slater determinants",
        "benchmarks/lcgs/rodriguez_guzman_2014_fed/",
      ],
      [
        "Beyond pair correlations",
        "Use four-mode blocks",
        "benchmarks/fermi_hubbard/kraus_hubbard/#table-i-13054577-10times-10-repulsive-hubbard-energies-and-pairing-witness-mathcalmrho",
      ],
    ],
  },
  {
    icon: "wigner",
    system: "Cavities and bosonic qubits",
    routes: [
      [
        "Dissipative dynamics",
        "WignerGaussianSum",
        "reference/gaussianx/vqs/#gaussianx.vqs.WignerGaussianSum",
        "Photon loss",
        "benchmarks/lcgs/tosca_2025_vmg/#figure-3-single-mode-observable-dynamics-and-exponential-n_g-convergence",
      ],
      [
        "Bosonic codes",
        "WignerGaussianSum",
        "reference/gaussianx/vqs/#gaussianx.vqs.WignerGaussianSum",
        "Cat and grid states",
        "benchmarks/lcgs/bourassa_2021_bosonic/#figure-9-wigner-functions-for-gkp-cat-and-single-photon-fock-states",
      ],
    ],
  },
];
export const tools = [
  [
    "geometry",
    "Build a model or state",
    "Define a Hamiltonian term or a trial state.",
    [
      ["Operators", "user_guide/new_model/#build-a-bosehubbard-hamiltonian"],
      ["Energy", "user_guide/new_model/#write-the-energy-of-a-quartic-oscillator"],
      ["Tangent geometry", "user_guide/new_model/#define-the-motion-of-a-new-state-family"],
    ],
  ],
  [
    "spectrum",
    "Check a small system",
    "Solve exactly in Fock space or with optional adapters.",
    [
      ["Fock space", "reference/gaussianx/fock/"],
      ["QuSpin", "reference/gaussianx/ed/#gaussianx.ed.QuSpinEDBackend"],
    ],
  ],
];
