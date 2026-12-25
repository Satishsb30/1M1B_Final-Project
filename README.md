# Quantum Teleportation Using Qiskit and Aer Simulator

Quantum Computing Virtual Internship, Project 12 (Intermediate level).

**Name:** [Your Name]  
**College:** [Your College]

## What it does
Teleports an unknown single-qubit state from Alice (q0) to Bob (q2) using one Bell pair and two classical bits. It uses mid-circuit measurement and `if_test` corrections.

It also includes:
- checks on 4 special states and 20 random states
- a test with the X or Z correction removed
- a noise comparison of dynamic and deferred circuits
- entanglement swapping with 4 qubits

## Files
| File | Description |
|---|---|
| `Quantum_Teleportation.ipynb` | Notebook with outputs |
| `teleportation.py` | Same code as a Python script |
| `Quantum_Teleportation_Report.docx` | Project report |
| `Quantum_Teleportation_Presentation.pptx` | Presentation |
| `figures/` | Graphs and circuit diagrams made by the code |
| `requirements.txt` | Package versions |

## How to run
Needs Python 3.

```bash
pip install -r requirements.txt
python teleportation.py
```

The script saves the figures in `figures/` and ends with `All checks passed.`

**Google Colab:** upload the notebook, remove the `#` from the `!pip install` line in the first code cell, run it, then choose Runtime > Run all.

## Results (simulator)
- Ideal fidelity: 1.000 for all tested states
- With my noise model, the dynamic circuit drops below the classical limit of 2/3 between p = 0.10 and p = 0.15

Small changes in counts are possible with other library versions or machines.

## Common errors
- `ModuleNotFoundError: qiskit_aer`: run `pip install qiskit-aer`
- Circuit drawing fails: run `pip install pylatexenc matplotlib`
- `StatevectorSampler cannot handle ControlFlowOp`: use `AerSimulator`, as this project does

## Acknowledgements
- Project brief: Quantum Computing Internship Handbook, Project 12
- Bennett et al., Physical Review Letters 70, 1895 (1993)
- An AI assistant (Claude by Anthropic) was used to write and test the code and draft the documents.
