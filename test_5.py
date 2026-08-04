import warnings
from scipy.sparse import SparseEfficiencyWarning
warnings.simplefilter('ignore', SparseEfficiencyWarning)

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator

from qiskit_nature.second_q.hamiltonians.lattices import LineLattice, BoundaryCondition
from qiskit_nature.second_q.hamiltonians import FermiHubbardModel
from qiskit_nature.second_q.mappers import JordanWignerMapper

# ==========================================
# 1. Configuration (4 Sites, Half-Filled)
# ==========================================
num_sites = 4
num_electrons_up = 2
num_electrons_down = 2
t = 1.0
U = 1.0
depth = 4  # Number of HVA layers

# ==========================================
# 2. Define Fermi-Hubbard Model & Qubits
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

# Exact Diagonalization
ham_matrix = hamiltonian.to_matrix()
exact_ground_energy = np.min(np.linalg.eigvalsh(ham_matrix))
print(f"Exact Ground State Energy (ED): {exact_ground_energy:.4f}")

# ==========================================
# 3. Build Hamiltonian Variational Ansatz (HVA)
# ==========================================
def build_hva_circuit(num_sites, depth):
    num_qubs = 2 * num_sites
    qc = QuantumCircuit(num_qubs)
    
    # Hartree-Fock Initial State (fill first N/2 up and down qubits)
    for i in range(num_sites // 2):
        qc.x(i)
        qc.x(i + num_sites)
        
    # Parameter counter
    param_index = 0
    
    # We will use a parameter vector inside the circuit definition
    from qiskit.circuit import ParameterVector
    total_params = depth * 2  # 2 parameters per layer (one for hopping, one for interaction)
    params = ParameterVector('theta', total_params)
    
    p_idx = 0
    for d in range(depth):
        theta_t = params[p_idx]
        theta_u = params[p_idx + 1]
        p_idx += 2
        
        # Layer 1: Hopping term (simulated via RXX + RYY gates on neighboring sites)
        for spin in [0, num_sites]:
            for i in range(num_sites - 1):
                q1 = i + spin
                q2 = i + 1 + spin
                qc.rxx(2 * theta_t, q1, q2)
                qc.ryy(2 * theta_t, q1, q2)
                
        # Layer 2: On-site interaction term (RZZ gates between up and down spin on same site)
        for i in range(num_sites):
            q_up = i
            q_down = i + num_sites
            qc.rzz(2 * theta_u, q_up, q_down)
            
    return qc, params

ansatz, circuit_params = build_hva_circuit(num_sites, depth)
print(f"Number of parameters in HVA Ansatz: {len(circuit_params)}")

# ==========================================
# 4. VQE Execution
# ==========================================
estimator = StatevectorEstimator()
energy_history = []

def cost_function(parameter_values):
    # Bind parameters to the ansatz circuit
    bound_circuit = ansatz.assign_parameters(parameter_values)
    pub = (bound_circuit, hamiltonian, [])
    job = estimator.run([pub])
    energy = job.result()[0].data.evs
    energy_history.append(float(energy))
    return float(energy)

# Initialize parameters near zero
np.random.seed(42)
initial_params = np.random.uniform(0.01, 0.1, len(circuit_params))

print("\nStarting HVA VQE Execution...")
opt_result = minimize(
    cost_function,
    initial_params,
    method="SLSQP",
    options={'maxiter': 600, 'ftol': 1e-6}
)

vqe_energy = opt_result.fun
print(f"\nVQE Ground State Energy: {vqe_energy:.4f}")
print(f"Energy Difference (VQE - Exact): {abs(vqe_energy - exact_ground_energy):.6f}")

# ==========================================
# 5. Convergence Plot
# ==========================================
plt.figure(figsize=(8, 5))
plt.plot(energy_history, label="HVA VQE Energy", color='blue', linewidth=2)
plt.axhline(y=exact_ground_energy, color='red', linestyle='--', label=f"Exact ED Energy ({exact_ground_energy:.4f})")
plt.title(f"HVA Fermi-Hubbard 1D ({num_sites} Sites, Depth={depth})")
plt.xlabel("Function Evaluations")
plt.ylabel("Energy")
plt.legend()
plt.grid(True, linestyle=':', alpha=0.7)
plt.tight_layout()
plt.show()
