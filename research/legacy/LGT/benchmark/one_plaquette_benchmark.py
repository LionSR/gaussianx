import matplotlib.pyplot as plt

import numpy as np
from scipy import special


def E_mat(g_square):  # ground state
    q_mat = -1 / g_square**2
    a_mat = special.mathieu_a(0, q_mat)
    E_mat = 1 / g_square + g_square * a_mat / 2
    return E_mat


def E_mat_1(g_square):  # first excited state
    q_mat = -1 / g_square**2
    a_mat = special.mathieu_b(1, q_mat)
    E_mat = 1 / g_square + g_square * a_mat / 2
    return E_mat


# exact energy eigenvalues of one-plaquette problem via Mathieu's equation
gvec_square = np.arange(0.1, 4.1, 0.1)
Evec_gs = []
Evec_1 = []

# compute and print ground state energies
for g_square in gvec_square:
    Evec_gs.append(E_mat(g_square))
    Evec_1.append(E_mat_1(g_square))
    print("g^2:", np.round(g_square, decimals=2), "E_GS:", E_mat(g_square))
Evec_gs = np.asarray(Evec_gs)
Evec_1 = np.asarray(Evec_1)

# plot ground state energies
fig, ax = plt.subplots(1, 1)
ax.plot(gvec_square, Evec_gs, "P", label="Exact GS one plaquette")
ax.set_xlabel("g²")
ax.set_ylabel("E")
ax.set_ylim([0.02, 1.05])
fig.tight_layout()
ax.legend(loc="upper right")
fig.savefig("figs/one_plaquette_benchmark.pdf", bbox_inches="tight")
# plt.show()
