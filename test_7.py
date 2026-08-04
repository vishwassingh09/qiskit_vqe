import time
import warnings
from scipy.sparse import SparseEfficiencyWarning
warnings.simplefilter('ignore', SparseEfficiencyWarning)

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.circuit.library import excitation_preserving
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator

from qiskit_nature.second_q.hamiltonians.lattices import LineLattice, BoundaryCondition
from qiskit_nature.second_q.hamiltonians import FermiHubbardModel
from qiskit_nature.second_q.mappers import JordanWignerMapper

# ==========================================
# 1. Configuration (2 Sites, Half-Filled)
# ==========================================
num_sites = 2
num_electrons_up = 1
num_electrons_down = 1
t = 1.0
U = 1.0

# ==========================================
# 2. Define Fermi-Hubbard Model
# ==========================================
lattice = LineLattice(num_nodes=num_sites, boundary_condition=BoundaryCondition.OPEN)
fermi_hubbard = FermiHubbardModel(
    lattice.uniform_parameters(uniform_interaction=-t, uniform_onsite_potential=0.0),
    onsite_interaction=U,
)

mapper = JordanWignerMapper()
qubit_op = mapper.map(fermi_hubbard.second_q_op())
hamiltonian = SparsePauliOp(qubit_op.paulis, qubit_op.coeffs)
num_qubits = hamiltonian.num_qubits 

print(f"System: {num_sites} Sites, {num_electrons_up} Up, {num_electrons_down} Down")

# Exact Diagonalization
ham_matrix = hamiltonian.to_matrix()
exact_ground_energy = np.min(np.linalg.eigvalsh(ham_matrix))
print(f"Exact Ground State Energy (ED): {exact_ground_energy:.4f}")

# ==========================================
# 3. Build MAXIMUM EXPRESSIVITY Ansatz
# ==========================================
init_state = QuantumCircuit(num_qubits)
for i in range(num_electrons_up):
    init_state.x(i)
for i in range(num_electrons_down):
    init_state.x(i + num_sites)

# CRITICAL FIX: Use 'full' entanglement and reps=4 to capture cross-spin interactions!
ansatz_body = excitation_preserving(num_qubits, reps=4, entanglement='full')
ansatz = init_state.compose(ansatz_body)

print(f"Number of parameters in Ansatz: {ansatz.num_parameters}")

# ==========================================
# 4. VQE Execution
# ==========================================
estimator = StatevectorEstimator()
energy_history = []

def cost_function(params):
    pub = (ansatz, hamiltonian, params)
    job = estimator.run([pub])
    energy = job.result()[0].data.evs
    energy_history.append(float(energy))
    return float(energy)

# The "Nudge"
np.random.seed(42)
initial_params = np.random.uniform(-0.05, 0.05, ansatz.num_parameters)

print("\nStarting Fully-Entangled VQE Execution...")

# --- START TIMER ---
start_time = time.time()

opt_result = minimize(
    cost_function,
    initial_params,
    method="L-BFGS-B", 
    options={'maxiter': 2000, 'ftol': 1e-7}
)

# --- END TIMER ---
end_time = time.time()
execution_time = end_time - start_time
minutes = int(execution_time // 60)
seconds = execution_time % 60

vqe_energy = opt_result.fun
print(f"\nVQE Ground State Energy: {vqe_energy:.4f}")
print(f"Energy Difference (VQE - Exact): {abs(vqe_energy - exact_ground_energy):.8f}")
print(f"VQE Execution Time: {execution_time:.2f} seconds ({minutes}m {seconds:.2f}s)")

# ==========================================
# 5. Convergence Plot
# ==========================================
plt.figure(figsize=(8, 5))
plt.plot(energy_history, label="VQE Energy", color='blue', linewidth=2)
plt.axhline(y=exact_ground_energy, color='red', linestyle='--', label=f"Exact ED Energy ({exact_ground_energy:.4f})")
plt.title(f"Fully Entangled Fermi-Hubbard 1D ({num_sites} Sites)")
plt.xlabel("Function Evaluations")
plt.ylabel("Energy")
plt.legend()
plt.grid(True, linestyle=':', alpha=0.7)
plt.tight_layout()
plt.show()
