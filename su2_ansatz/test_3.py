import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.circuit.library import efficient_su2
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator

from qiskit_nature.second_q.hamiltonians.lattices import LineLattice, BoundaryCondition
from qiskit_nature.second_q.hamiltonians import FermiHubbardModel
from qiskit_nature.second_q.mappers import JordanWignerMapper

# ==========================================
# 1. Configuration (Set your parameters here)
# ==========================================
num_sites = 4         # Any integer (e.g., 2, 4, 6, 8...)
num_electrons_up = 2  # Number of spin-up electrons
num_electrons_down = 1 # Number of spin-down electrons
t = 1.0               # Hopping parameter
U = 1.0               # On-site interaction parameter

# Input Validation
if num_electrons_up > num_sites or num_electrons_down > num_sites:
    raise ValueError("Number of spin-up or spin-down electrons cannot exceed the number of sites (Pauli exclusion principle).")

# ==========================================
# 2. Define General 1D Fermi-Hubbard Model
# ==========================================
lattice = LineLattice(num_nodes=num_sites, boundary_condition=BoundaryCondition.OPEN)

fermi_hubbard = FermiHubbardModel(
    lattice.uniform_parameters(uniform_interaction=-t, uniform_onsite_potential=0.0),
    onsite_interaction=U,
)

# Map to Qubits using Jordan-Wigner
# This is the most straight-forward mapping, mapping one spin-orbital to one qubit
mapper = JordanWignerMapper()
qubit_op = mapper.map(fermi_hubbard.second_q_op())
hamiltonian = SparsePauliOp(qubit_op.paulis, qubit_op.coeffs)
num_qubits = hamiltonian.num_qubits  # This will always be 2 * num_sites

print(f"System: {num_sites} Sites, {num_electrons_up} Up-Electrons, {num_electrons_down} Down-Electrons")
print(f"Number of qubits required: {num_qubits}")

# ==========================================
# 3. Exact Diagonalization (for benchmarking small systems)
# ==========================================
if num_sites <= 6:
    print("Computing exact ground state via ED...")
    ham_matrix = hamiltonian.to_matrix()
    exact_ground_energy = np.min(np.linalg.eigvalsh(ham_matrix))
    print(f"Exact Ground State Energy (ED): {exact_ground_energy:.4f}")
else:
    exact_ground_energy = None
    print("Skipping Exact Diagonalization (system too large for standard RAM).")

# ==========================================
# 4. Build Generalized Ansatz
# ==========================================
# Initialize the state based on the block orbital ordering:
# Block 1 (Qubits 0 to N-1): Spin-up orbitals
# Block 2 (Qubits N to 2N-1): Spin-down orbitals

init_state = QuantumCircuit(num_qubits)

# Populate spin-up electrons
for i in range(num_electrons_up):
    init_state.x(i)

# Populate spin-down electrons (offset by num_sites)
for i in range(num_electrons_down):
    init_state.x(i + num_sites) 

# Ansatz Depth: Scale depth with the number of sites to capture correlation
ansatz_depth = max(2, num_sites)
ansatz_body = efficient_su2(num_qubits, reps=ansatz_depth, entanglement='linear')
ansatz = init_state.compose(ansatz_body)

print(f"Number of parameters in Ansatz (depth={ansatz_depth}): {ansatz.num_parameters}")

# ==========================================
# 5. VQE Execution
# ==========================================
estimator = StatevectorEstimator()
energy_history = []

def cost_function(params):
    pub = (ansatz, hamiltonian, params)
    job = estimator.run([pub])
    energy = job.result()[0].data.evs
    energy_history.append(float(energy))
    return float(energy)

np.random.seed(42)
initial_params = np.random.uniform(-np.pi, np.pi, ansatz.num_parameters)

print(f"\nStarting Optimized VQE Execution for {num_sites} sites...")
opt_result = minimize(
    cost_function,
    initial_params,
    method="SLSQP",
    options={'maxiter': 1000, 'ftol': 1e-6}
)

vqe_energy = opt_result.fun
print(f"\nVQE Ground State Energy: {vqe_energy:.4f}")
if exact_ground_energy:
    print(f"Energy Difference (VQE - Exact): {abs(vqe_energy - exact_ground_energy):.6f}")

# ==========================================
# 6. Convergence Plot
# ==========================================
plt.figure(figsize=(8, 5))
plt.plot(energy_history, label="VQE Energy", color='blue', linewidth=2)
if exact_ground_energy:
    plt.axhline(y=exact_ground_energy, color='red', linestyle='--', label=f"Exact ED Energy ({exact_ground_energy:.4f})")
plt.title(f"General Fermi-Hubbard 1D ({num_sites} Sites, t={t}, U={U})")
plt.xlabel("Function Evaluations")
plt.ylabel("Energy")
plt.legend()
plt.grid(True, linestyle=':', alpha=0.7)
plt.tight_layout()
plt.show()
