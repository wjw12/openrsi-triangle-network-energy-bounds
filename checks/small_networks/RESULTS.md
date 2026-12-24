# Exact and variational energies of small networks

Energy per spin, J = 1. Ring = shortest ring. All values are floating point, without error bounds.

| Network | Spins | Ring | Energy per spin | Method |
|---|---|---|---|---|
| complete graph, 4 triangles | 6 | 3 | -0.500000 | exact diagonalization |
| all 5 connected networks with 8 triangles | 12 | 3 or 4 | lowest -0.469542 (ring 3), -0.453740 (ring 4, cube) | exact diagonalization |
| all 19 with 10 triangles | 15 | 3 to 5 | lowest -0.454869, -0.446889, -0.433275 (rings 3, 4, 5) | exact diagonalization |
| all 85 with 12 triangles | 18 | 3 to 5 | lowest -0.464625, -0.456231, -0.441636 | exact diagonalization |
| all 8 with 14 triangles and ring 5 | 21 | 5 | lowest -0.437759 | exact diagonalization |
| all 48 with 16 triangles and ring 5 | 24 | 5 | lowest -0.441647 | matrix product states, 500 states; three of them also by exact diagonalization, same to 1e-6 |
| Heawood graph | 21 | 6 | -0.436775 | exact diagonalization and matrix product states |
| Moebius-Kantor graph | 24 | 6 | -0.441249 | exact diagonalization |
| McGee graph | 36 | 7 | below -0.43672 | matrix product state, 1000 states: a variational upper bound |
| Tutte-Coxeter graph | 45 | 8 | below -0.43283 | matrix product state, 707 states: a variational upper bound |

`small_networks.py` produced the exact values, `second_program.py` is a separate program that reproduces the values of the complete graph, the Petersen graph (-0.433275), the Heawood graph and the Moebius-Kantor graph. `dmrg.py` needs the package block2.
`lattices.py` tests the counting lemma on random graphs and builds the hyperkagome lattice from coordinates.
