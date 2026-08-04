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
# 1. Configuration: N sites, N electrons (Half-Filling)
# ==========================================
num_sites = 4  # Try 2, 4, or 6. (Must be even for Sz=0)
num_electrons = num_sites 
t = 1.0
U = 1.0

if num_sites % 2 != 0:
    raise ValueError("Please choose an even number of sites for a balanced Sz=0 half-filled state.")

# ==========================================
# 2. Define General 1D Fermi-Hubbard Model
# ==========================================
lattice = LineLattice(num_nodes=num_sites, boundary_condition=BoundaryCondition.OPEN)
fermi_hubbard = FermiHubbardModel(
    lattice.uniform_parameters(uniform_interaction=-t, uniform_onsite_potential=0.0),
    onsite_interaction=U,
)

# Map to Qubits using Jordan-Wigner
mapper = JordanWignerMapper()
qubit_op = mapper.map(fermi_hubbard.second_q_op())
hamiltonian = SparsePauliOp(qubit_op.paulis, qubit_op.coeffs)
num_qubits = hamiltonian.num_qubits  # Always 2 * num_sites

print(f"System: {num_sites} Sites, {num_electrons} Electrons (Half-Filling)")
print(f"Number of qubits required: {num_qubits}")

# ==========================================
# 3. Exact Diagonalization (for comparison)
# ==========================================
if num_sites <= 6: # ED becomes very slow past 12 qubits
    print("Computing exact ground state via ED...")
    ham_matrix = hamiltonian.to_matrix()
    exact_ground_energy = np.min(np.linalg.eigvalsh(ham_matrix))
    print(f"Exact Ground State Energy (ED): {exact_ground_energy:.4f}")
else:
    exact_ground_energy = None
    print("Skipping Exact Diagonalization (lattice too large).")

# ==========================================
# 4. Build Generalized Ansatz for Half-Filling
# ==========================================
# In Qiskit, orbital ordering is:
# [site0_up, site1_up, ..., siteN-1_up, site0_down, site1_down, ..., siteN-1_down]

init_state = QuantumCircuit(num_qubits)

# Add N/2 spin-up electrons
for i in range(num_sites // 2):
    init_state.x(i)

# Add N/2 spin-down electrons
for i in range(num_sites // 2):
    init_state.x(i + num_sites) 

# Entanglement Depth: Half-filling requires more depth for strong correlation.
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
print(f"VQE Ground State Energy: {vqe_energy:.4f}")
if exact_ground_energy:
    print(f"Energy Difference (VQE - Exact): {abs(vqe_energy - exact_ground_energy):.6f}")

# ==========================================
# 6. Convergence Plot
# ==========================================
plt.figure(figsize=(8, 5))
plt.plot(energy_history, label="VQE Energy", color='blue', linewidth=2)
if exact_ground_energy:
    plt.axhline(y=exact_ground_energy, color='red', linestyle='--', label=f"Exact ED Energy ({exact_ground_energy:.4f})")
plt.title(f"Fermi-Hubbard Half-Filled 1D {num_sites}-Site VQE (t={t}, U={U})")
plt.xlabel("Function Evaluations")
plt.ylabel("Energy")
plt.legend()
plt.grid(True, linestyle=':', alpha=0.7)
plt.tight_layout()
plt.show()
