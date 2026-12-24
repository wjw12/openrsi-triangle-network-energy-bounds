# Log

Times are UTC-5, 23 and 24 December 2026.

| Time | Step |
|---|---|
| 16:20 | The method for corner-sharing tetrahedra is tried on the kagome lattice. |
| 17:11 | -0.45101 proved with a cluster of 21 spins. It does not beat the public bound for the kagome lattice, but the proof uses only that rings are not shorter than six. |
| 21:28 | Work on general networks starts; a referee examines the certificate for ring six. |
| 21:59 | Referee: correct, with small repairs to the text (the counting lemma, the format of the coefficients, a second evaluation of matrix products). |
| 22:25 to 23:03 | Certificates for rings five (22:25), seven (22:32) and nine, and the general theorem. |
| 23:38 | Second referee: correct, with small repairs. The checker now rejects part numbers that do not exist, and a program counts the ten parts of the proof for ring nine. |
| 23:43 | The proofs and tests for rings five, seven and nine repeated with the repaired programs. |
| 00:28 | The checker for ring six repaired as the first referee suggested; the proof passes again. |
| 00:36 | All proofs and tests pass from a clean copy of this repository. |

## What was checked

- Rings five, seven and nine: the referee built the matrices from the text with own programs and computed the lowest eigenvalue for all 1 + 21 + 1540 choices of labels. All lie above the target; the smallest distances are 1.0e-5, 4.9e-6 and 4.2e-8. The sum over the network was compared with H on actual graphs for rings five and seven; for ring nine only the cancellation at single triangles was tested.
- Ring six: the referee's own evaluation gives -0.45099950 against the target -0.45101; the sum was compared with H on seven graphs.
- The bounds hold for all networks whose energy could be computed.

## What was not checked

- The repairs after the two reports were not reviewed again. They change no coefficient.
- There is no second exact implementation.
- The smallest networks without rings shorter than seven and nine have 36 and 87 spins. Their energies are not known exactly, so the bounds for these cases are not tested directly.
