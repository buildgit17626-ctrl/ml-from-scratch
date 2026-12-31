# What does one more T gate cost?

A quantum circuit simulator in one C++ file. It runs on an ordinary computer and measures how much harder a circuit gets each time you add one T gate.

**The idea.** A quantum circuit is a list of small steps called gates. An ordinary computer can follow one family of gates, the Clifford gates (H, S, CNOT), quickly. The T gate is the hard one, and quantum computers need it. This program writes each T gate as a mix of two easy gates, `T = a*I + b*S`, and works with the mix.

| Method | Work for t T gates |
| --- | --- |
| Follow both parts of every T gate | 2^t easy circuits, exact answer |
| Pick one part at random, many times, and average | about 1.17^t / d^2 easy circuits, for an error of about d |

## Run it

```
g++ -O2 -std=c++17 tsim.cpp -o tsim
./tsim check              compare with the exact answer
./tsim cost               measure the cost of each T gate (about 2 minutes)
./tsim run demo.txt 000   amplitude of 000 for the circuit in demo.txt
```

A circuit file starts with the number of qubits. Then one gate per line: `H 0`, `S 0`, `T 0`, `C 0 1` (CNOT: control, target) or `Z 0 1` (controlled Z). The first digit of the output is qubit 0.

## Results

- **It is correct.** 2,000 random Clifford circuits and 320 random Clifford+T circuits match the full state vector to about 15 decimal places.
- **Samples.** From 4 to 40 T gates (8 qubits), each extra T gate multiplied the samples needed by 1.168. Theory says 1.172.
- **Real time.** From 24 to 48 T gates (12 qubits), running time grew by about 1.2 times per T gate. That is more than 1.17, because the circuit also gets longer, so every sample costs more.

The 1.17 is a known result, not a new one. This program checks it.

## Limits

- It estimates single amplitudes. It does not yet draw output samples, or estimate probabilities by fast norm estimation, which larger circuits need.
- For random circuits on many qubits each amplitude is tiny, so a fixed error of 0.1 says little about it.
- At most 63 qubits.

## Sources

- S. Bravyi and D. Gosset, [Improved classical simulation of quantum circuits dominated by Clifford gates](https://arxiv.org/abs/1601.07601) (2016).
- S. Bravyi, D. Browne, P. Calpin, E. Campbell, D. Gosset and M. Howard, Simulation of quantum circuits by low-rank stabilizer decompositions, Quantum 3, 181 (2019). The CH form and the sampling method come from here.

This version was written with the help of an AI assistant (Claude). A version written by hand is planned before May 2027.
