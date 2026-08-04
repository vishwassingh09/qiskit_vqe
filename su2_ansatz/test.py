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
# 1. Define Fermi-Hubbard Model (2 sites, t=1, U=1)
# ==========================================
num_sites = 2
t, U = 1.0, 1.0

lattice = LineLattice(num_nodes=num_sites, boundary_condition=BoundaryCondition.OPEN)
fermi_hubbard = FermiHubbardModel(
    lattice.uniform_parameters(uniform_interaction=-t, uniform_onsite_potential=0.0),
    onsite_interaction=U,
)

# Map to Qubits (Jordan-Wigner)
mapper = JordanWignerMapper()
qubit_op = mapper.map(fermi_hubbard.second_q_op())
hamiltonian = SparsePauliOp(qubit_op.paulis, qubit_op.coeffs)

# Exact Ground State Energy
ham_matrix = hamiltonian.to_matrix()
exact_ground_energy = np.min(np.linalg.eigvalsh(ham_matrix))
print(f"Exact Ground State Energy: {exact_ground_energy:.4f}")

# ==========================================
# 2. Build Improved Ansatz (HF Initial State + Depth 2)
# ==========================================
num_qubits = hamiltonian.num_qubits  # 4 qubits

# Step A: Initialize 2 electrons (1 spin-up on site 0, 1 spin-down on site 1)
init_state = QuantumCircuit(num_qubits)
init_state.x(0)  # Spin-up at site 0
init_state.x(3)  # Spin-down at site 1

# Step B: Combine initial state with efficient_su2 (reps=2 for sufficient depth)
ansatz_body = efficient_su2(num_qubits, reps=2, entanglement='linear')
ansatz = init_state.compose(ansatz_body)

print(f"Number of parameters in Ansatz: {ansatz.num_parameters}")

# ==========================================
# 3. VQE Execution using SLSQP Optimizer
# ==========================================
estimator = StatevectorEstimator()
energy_history = []

def cost_function(params):
    pub = (ansatz, hamiltonian, params)
    job = estimator.run([pub])
    energy = job.result()[0].data.evs
    energy_history.append(float(energy))
    return float(energy)

# Random parameter initialization
np.random.seed(42)
initial_params = np.random.uniform(-np.pi, np.pi, ansatz.num_parameters)

print("\nStarting Optimized VQE Execution...")
opt_result = minimize(
    cost_function,
    initial_params,
    method="SLSQP",  # Gradient-based optimizer for statevector simulations
    options={'maxiter': 300, 'ftol': 1e-7}
)

vqe_energy = opt_result.fun
print(f"VQE Ground State Energy: {vqe_energy:.4f}")
print(f"Energy Difference (VQE - Exact): {abs(vqe_energy - exact_ground_energy):.6f}")

# ==========================================
# 4. Convergence Plot
# ==========================================
plt.figure(figsize=(8, 5))
plt.plot(energy_history, label="VQE Energy (SLSQP + Initial State)", color='blue', linewidth=2)
plt.axhline(y=exact_ground_energy, color='red', linestyle='--', label=f"Exact ED Energy ({exact_ground_energy:.4f})")
plt.title(f"Fermi-Hubbard 2-Site VQE Convergence (t={t}, U={U})")
plt.xlabel("Function Evaluations")
plt.ylabel("Energy")
plt.legend()
plt.grid(True, linestyle=':', alpha=0.7)
plt.tight_layout()
plt.show()
