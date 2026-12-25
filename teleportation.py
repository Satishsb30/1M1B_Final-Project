# %% [markdown]
# # Quantum Teleportation Using Qiskit and Aer Simulator
# Quantum Computing Virtual Internship, Project 12 (Intermediate)
#
# Alice wants to send an unknown qubit state to Bob. She cannot copy it, so we use
# one shared Bell pair and two classical bits to move the state to Bob's qubit.

# %% [markdown]
# ## 1. Imports and settings
# The seed is fixed so that the same results come out on every run
# (with the same library versions).

# %%
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import qiskit
import qiskit_aer
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import UGate
from qiskit.quantum_info import DensityMatrix, Statevector, state_fidelity
from qiskit.visualization import plot_bloch_multivector, plot_histogram
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

SEED = 42
SHOTS = 2048
os.makedirs("figures", exist_ok=True)
print("Qiskit", qiskit.__version__, "| Qiskit Aer", qiskit_aer.__version__)


def save_figure(fig, name):
    """Save a figure in figures/ and also show it if we are in a notebook."""
    fig.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        from IPython.display import display
        display(fig)
    plt.close(fig)

# %% [markdown]
# ## 2. The teleportation circuit
# * q0: the state Alice wants to send
# * q1: Alice's half of the Bell pair
# * q2: Bob's half of the Bell pair
#
# `U(theta, phi, 0)` prepares cos(theta/2)|0> + e^(i phi) sin(theta/2)|1> on q0.
# After teleporting, we apply the inverse gate on Bob's qubit. If Bob really got
# the state, the inverse brings his qubit back to |0>.


# %%
def teleport_circuit(theta, phi, dynamic=True, use_x=True, use_z=True, verify=True):
    """Build the teleportation circuit.

    dynamic=True  : measure in the middle and correct using if_test
    dynamic=False : deferred measurement (CX and CZ instead of if_test)
    use_x, use_z  : set to False to see what happens without a correction
    verify        : apply the inverse gate on Bob's qubit and measure it
    """
    q = QuantumRegister(3, "q")
    crz = ClassicalRegister(1, "crz")   # result of q0, decides the Z gate
    crx = ClassicalRegister(1, "crx")   # result of q1, decides the X gate
    crb = ClassicalRegister(1, "bob")   # Bob's check bit
    qc = QuantumCircuit(q, crz, crx, crb)

    message = UGate(theta, phi, 0)
    qc.append(message, [0])
    qc.barrier()

    qc.h(1)                 # Bell pair between q1 and q2
    qc.cx(1, 2)
    qc.barrier()

    qc.cx(0, 1)             # Alice's Bell-basis measurement
    qc.h(0)

    if dynamic:
        qc.measure(0, crz)
        qc.measure(1, crx)
        qc.barrier()
        if use_x:
            with qc.if_test((crx, 1)):
                qc.x(2)
        if use_z:
            with qc.if_test((crz, 1)):
                qc.z(2)
    else:
        if use_x:
            qc.cx(1, 2)
        if use_z:
            qc.cz(0, 2)
        qc.measure(0, crz)
        qc.measure(1, crx)

    if verify:
        qc.barrier()
        qc.append(message.inverse(), [2])
        qc.measure(2, crb)
    return qc


def run(qc, noise_model=None, shots=SHOTS, seed=SEED):
    """Run a circuit on Aer and return the counts.

    Seeds for different tests are kept far apart. With seeds next to each other
    we got almost the same random counts in every test.
    """
    sim = AerSimulator(noise_model=noise_model, seed_simulator=seed)
    compiled = transpile(qc, sim, optimization_level=0)
    return sim.run(compiled, shots=shots).result().get_counts()


def fidelity_from_counts(counts):
    """Fraction of shots in which Bob's check bit is 0.

    Keys look like 'bob crx crz', for example '0 1 0'.
    """
    good = sum(n for key, n in counts.items() if key.split()[0] == "0")
    return good / sum(counts.values())


def alice_distribution(counts):
    """Counts of Alice's two bits, written as 'crx crz'."""
    result = {"00": 0, "01": 0, "10": 0, "11": 0}
    for key, n in counts.items():
        _, x_bit, z_bit = key.split()
        result[x_bit + z_bit] += n
    return result


# %% [markdown]
# ## 3. One example run

# %%
THETA, PHI = np.pi / 3, np.pi / 4
qc = teleport_circuit(THETA, PHI)
save_figure(qc.draw("mpl", fold=-1), "circuit")
print(qc.draw(fold=120))

counts = run(qc)
example_alice = alice_distribution(counts)
example_fidelity = fidelity_from_counts(counts)
print("Raw counts (bob crx crz):", counts)
print("Alice's bits (crx crz):  ", example_alice)
print("Fidelity:                ", example_fidelity)

fig = plot_histogram(example_alice, title="Alice's measurement results")
save_figure(fig, "alice_histogram")
fig = plot_histogram(
    {"0": int(round(example_fidelity * SHOTS)),
     "1": SHOTS - int(round(example_fidelity * SHOTS))},
    title="Bob's check bit after the inverse gate")
save_figure(fig, "bob_histogram")

# %% [markdown]
# ## 4. Bloch sphere comparison
# Here we skip the inverse gate and ask the simulator for Bob's qubit state.
# This is only possible on a simulator, not on real hardware.

# %%
alice_state = Statevector(UGate(THETA, PHI, 0).to_matrix()[:, 0])

bob_qc = teleport_circuit(THETA, PHI, verify=False)
bob_qc.save_density_matrix([2])
sim = AerSimulator(method="density_matrix", seed_simulator=SEED)
data = sim.run(transpile(bob_qc, sim, optimization_level=0), shots=SHOTS).result().data()
bob_state = DensityMatrix(data["density_matrix"])

bloch_fidelity = state_fidelity(alice_state, bob_state)
print("State fidelity between Alice and Bob:", round(bloch_fidelity, 6))

save_figure(plot_bloch_multivector(alice_state), "bloch_alice")
save_figure(plot_bloch_multivector(bob_state), "bloch_bob")

# %% [markdown]
# ## 5. Test on special states and 20 random states

# %%
named_states = {
    "|0>": (0.0, 0.0),
    "|1>": (np.pi, 0.0),
    "|+>": (np.pi / 2, 0.0),
    "|+i>": (np.pi / 2, np.pi / 2),
}
rng = np.random.default_rng(SEED)
random_states = [(np.arccos(1 - 2 * rng.random()), 2 * np.pi * rng.random())
                 for _ in range(20)]   # spread evenly over the Bloch sphere

named_results = {}
for i, (name, (t, p)) in enumerate(named_states.items()):
    c = run(teleport_circuit(t, p), seed=SEED + 10000 * (i + 1))
    named_results[name] = (alice_distribution(c), fidelity_from_counts(c))
    print(f"{name:5s} Alice {named_results[name][0]}  fidelity {named_results[name][1]:.4f}")

random_fidelities = [fidelity_from_counts(run(teleport_circuit(t, p), seed=SEED + 10000 * (i + 10)))
                     for i, (t, p) in enumerate(random_states)]
print("20 random states: min", min(random_fidelities), "max", max(random_fidelities))

# %% [markdown]
# ## 6. What if a correction is missing?
# This shows why both X and Z are needed, and why testing only |0> and |1> is not enough.

# %%
missing = {}
for label, use_x, use_z in [("both", True, True), ("no Z", True, False), ("no X", False, True)]:
    missing[label] = {
        name: fidelity_from_counts(run(teleport_circuit(t, p, use_x=use_x, use_z=use_z)))
        for name, (t, p) in named_states.items()}
    print(f"{label:5s}", {k: round(v, 3) for k, v in missing[label].items()})

# %% [markdown]
# ## 7. Noise test: dynamic circuit vs deferred measurement
# Noise model (a simple made-up one, not copied from a real device):
# * two-qubit gates: depolarizing error p
# * one-qubit gates: depolarizing error p/10
# * measurement: bit flips with probability p


# %%
def make_noise(p):
    noise = NoiseModel()
    if p > 0:
        noise.add_all_qubit_quantum_error(depolarizing_error(p, 2), ["cx", "cz"])
        noise.add_all_qubit_quantum_error(depolarizing_error(p / 10, 1), ["h", "u", "x", "z"])
        noise.add_all_qubit_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]))
    return noise


noise_levels = [0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30]
noise_results = {"dynamic": [], "deferred": []}
for p in noise_levels:
    model = make_noise(p)
    for label, dyn in [("dynamic", True), ("deferred", False)]:
        values = [fidelity_from_counts(run(teleport_circuit(t, f, dynamic=dyn), model, seed=SEED + 10000 * (i + 10)))
                  for i, (t, f) in enumerate(random_states)]
        noise_results[label].append(float(np.mean(values)))
    print(f"p={p:.2f}  dynamic={noise_results['dynamic'][-1]:.4f}  "
          f"deferred={noise_results['deferred'][-1]:.4f}")

plt.figure(figsize=(8, 4.5))
plt.plot(noise_levels, noise_results["dynamic"], "o-", label="Dynamic (if_test)")
plt.plot(noise_levels, noise_results["deferred"], "s--", label="Deferred (CX, CZ)")
plt.axhline(2 / 3, color="red", linestyle=":", label="Classical limit 2/3")
plt.xlabel("Noise level p")
plt.ylabel("Average fidelity (20 states)")
plt.title("Effect of noise on teleportation")
plt.legend()
plt.grid(alpha=0.3)
save_figure(plt.gcf(), "noise")

# %% [markdown]
# ## 8. Extension: entanglement swapping (4 qubits)
# We make two Bell pairs (q0,q1) and (q2,q3). Measuring q1 and q2 in the Bell basis
# leaves q0 and q3 entangled, although they never interacted directly.
# For a |Phi+> pair, q0 and q3 should agree in the Z basis and in the X basis.


# %%
def swapping_circuit(basis="Z"):
    q = QuantumRegister(4, "q")
    m1 = ClassicalRegister(1, "m1")
    m2 = ClassicalRegister(1, "m2")
    end = ClassicalRegister(2, "end")
    qc = QuantumCircuit(q, m1, m2, end)
    qc.h(0)
    qc.cx(0, 1)
    qc.h(2)
    qc.cx(2, 3)
    qc.barrier()
    qc.cx(1, 2)
    qc.h(1)
    qc.measure(1, m1)
    qc.measure(2, m2)
    with qc.if_test((m2, 1)):
        qc.x(3)
    with qc.if_test((m1, 1)):
        qc.z(3)
    qc.barrier()
    if basis == "X":
        qc.h(0)
        qc.h(3)
    qc.measure(0, end[0])
    qc.measure(3, end[1])
    return qc


save_figure(swapping_circuit().draw("mpl", fold=-1), "swapping")

swap_results = {}
for seed, basis in [(SEED + 500000, "Z"), (SEED + 600000, "X")]:
    totals = {}
    for key, n in run(swapping_circuit(basis), seed=seed).items():
        end_bits = key.split()[0]
        totals[end_bits] = totals.get(end_bits, 0) + n
    swap_results[basis] = dict(sorted(totals.items()))
    print(basis, "basis, (q3 q0) counts:", swap_results[basis])

# %% [markdown]
# ## 9. Checks
# If any of these fail, the program stops with an error.

# %%
assert min(random_fidelities) == 1.0
assert all(f == 1.0 for _, f in named_results.values())
assert bloch_fidelity > 0.999999
assert all(set(c) <= {"00", "11"} for c in swap_results.values())
print("All checks passed.")
