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
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qiskit_nature.second_q.hamiltonians.lattices import LineLattice, BoundaryCondition
from qiskit_nature.second_q.hamiltonians import FermiHubbardModel
from qiskit_nature.second_q.mappers import JordanWignerMapper

# --- IBM RUNTIME IMPORTS ---
from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2, Session
from qiskit_ibm_runtime.options import EstimatorOptions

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

# Exact Diagonalization
ham_matrix = hamiltonian.to_matrix()
exact_ground_energy = np.min(np.linalg.eigvalsh(ham_matrix))
print(f"Exact Ground State Energy (ED): {exact_ground_energy:.4f}")

# ==========================================
# 3. Connect to IBM Quantum Hardware
# ==========================================
print("\nConnecting to IBM Quantum...")
service = QiskitRuntimeService()

# Find the least busy actual quantum computer (with at least enough qubits)
backend = service.least_busy(simulator=False, operational=True, min_num_qubits=num_qubits)
print(f"Selected Backend: {backend.name}")

# ==========================================
# 4. Build & Transpile the Ansatz
# ==========================================
init_state = QuantumCircuit(num_qubits)
for i in range(num_electrons_up):
    init_state.x(i)
for i in range(num_electrons_down):
    init_state.x(i + num_sites)

# HARDWARE FIX: Changed to 'linear' entanglement to reduce SWAP gate noise on real chips
ansatz_body = excitation_preserving(num_qubits, reps=2, entanglement='linear')
ansatz = init_state.compose(ansatz_body)

# HARDWARE REQUIREMENT: Transpile circuit and observables for the specific backend (ISA compilation)
print("Transpiling circuit for physical hardware...")
pass_manager = generate_preset_pass_manager(optimization_level=3, backend=backend)
isa_circuit = pass_manager.run(ansatz)
isa_observable = hamiltonian.apply_layout(isa_circuit.layout)

# ==========================================
# 5. VQE Execution via IBM Session
# ==========================================
energy_history = []
np.random.seed(42)
initial_params = np.random.uniform(-0.05, 0.05, ansatz.num_parameters)

# Configure Estimator with error mitigation
options = EstimatorOptions()
options.resilience_level = 1 # Enables basic error mitigation (TREX)
options.optimization_level = 1

print(f"\nStarting Hardware VQE Execution on {backend.name}...")
start_time = time.time()

# Use a Context Manager for the Session so you don't lose your queue spot
with Session(backend=backend) as session:
    estimator = EstimatorV2(session=session, options=options)
    
    def cost_function(params):
        pub = (isa_circuit, isa_observable, params)
        # For real hardware, run the job and wait for the result
        job = estimator.run([pub])
        result = job.result()[0]
        energy = result.data.evs
        energy_history.append(float(energy))
        print(f"Eval {len(energy_history)}: Energy = {float(energy):.4f}")
        return float(energy)
    
    # HARDWARE FIX: Use COBYLA for fewer evaluations. L-BFGS-B will take too long on real hardware.
    opt_result = minimize(
        cost_function,
        initial_params,
        method="COBYLA", 
        options={'maxiter': 30} # Extremely restricted for free-tier testing!
    )

end_time = time.time()
execution_time = end_time - start_time

print(f"\nVQE Ground State Energy (Noisy): {opt_result.fun:.4f}")
print(f"Hardware Execution Time: {execution_time:.2f} seconds")

# ==========================================
# 6. Convergence Plot
# ==========================================
plt.figure(figsize=(8, 5))
plt.plot(energy_history, label="Hardware VQE Energy", color='blue', linewidth=2, marker='o')
plt.axhline(y=exact_ground_energy, color='red', linestyle='--', label=f"Exact ED Energy ({exact_ground_energy:.4f})")
plt.title(f"Real Hardware VQE ({backend.name}) - 2 Sites")
plt.xlabel("Function Evaluations")
plt.ylabel("Energy")
plt.legend()
plt.grid(True, linestyle=':', alpha=0.7)
plt.show()
