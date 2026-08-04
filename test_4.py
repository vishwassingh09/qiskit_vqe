import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator

from qiskit_nature.second_q.hamiltonians.lattices import LineLattice, BoundaryCondition
from qiskit_nature.second_q.hamiltonians import FermiHubbardModel
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock

# ==========================================
# 1. Configuration (4 Sites, Half-Filled)
# ==========================================
num_sites = 4
num_electrons_up = 2
num_electrons_down = 2
t = 1.0
U = 1.0

# ==========================================
# 2. Define General 1D Fermi-Hubbard Model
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
print(f"Number of qubits required: {num_qubits}")

# ==========================================
# 3. Exact Diagonalization
# ==========================================
ham_matrix = hamiltonian.to_matrix()
exact_ground_energy = np.min(np.linalg.eigvalsh(ham_matrix))
print(f"Exact Ground State Energy (ED): {exact_ground_energy:.4f}")

# ==========================================
# 4. Build Physically Motivated Ansatz (UCCSD)
# ==========================================
num_spatial_orbitals = num_sites
num_particles = (num_electrons_up, num_electrons_down)

# The Hartree-Fock state ensures we start in the correct particle sector
initial_state = HartreeFock(
    num_spatial_orbitals=num_spatial_orbitals,
    num_particles=num_particles,
    qubit_mapper=mapper,
)

# UCCSD strictly conserves particle number and spin
ansatz = UCCSD(
    num_spatial_orbitals=num_spatial_orbitals,
    num_particles=num_particles,
    qubit_mapper=mapper,
    initial_state=initial_state,
)

print(f"Number of parameters in UCCSD Ansatz: {ansatz.num_parameters}")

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

# Initialize parameters to 0 (Starting exactly at the Hartree-Fock state)
initial_params = np.zeros(ansatz.num_parameters)

print("\nStarting UCCSD VQE Execution... (This may take a minute)")
opt_result = minimize(
    cost_function,
    initial_params,
    method="SLSQP",
    options={'maxiter': 1000, 'ftol': 1e-6}
)

vqe_energy = opt_result.fun
print(f"\nVQE Ground State Energy: {vqe_energy:.4f}")
print(f"Energy Difference (VQE - Exact): {abs(vqe_energy - exact_ground_energy):.6f}")

# ==========================================
# 6. Convergence Plot
# ==========================================
plt.figure(figsize=(8, 5))
plt.plot(energy_history, label="UCCSD VQE Energy", color='blue', linewidth=2)
plt.axhline(y=exact_ground_energy, color='red', linestyle='--', label=f"Exact ED Energy ({exact_ground_energy:.4f})")
plt.title(f"UCCSD Fermi-Hubbard 1D ({num_sites} Sites, t={t}, U={U})")
plt.xlabel("Function Evaluations")
plt.ylabel("Energy")
plt.legend()
plt.grid(True, linestyle=':', alpha=0.7)
plt.tight_layout()
plt.show()
