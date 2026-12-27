# Lower bounds on the energy of spin-1/2 networks of corner-sharing triangles

## Result

A network is a finite graph in which every vertex has three neighbours. Every edge carries a spin 1/2, and all pairs of edges that share a vertex are coupled by S_i·S_j (J = 1). The vertices are triangles of spins, and every spin belongs to exactly two triangles. A ring is a closed path of triangles. N is the number of spins.

**Theorem.** If no ring is shorter than g, then H >= -c(g) N in every state:

| no ring shorter than | bound on the energy per spin | examples |
|---|---|---|
| 5 | **-0.4573** | |
| 6 | **-0.45101** | kagome lattice |
| 7 | **-0.44895** | |
| 9 | **-0.4472** | hyperkagome lattice (shortest ring ten) |

The network can be a lattice or disordered. The bounds also hold with open boundaries. If spins are missing, they hold with N equal to the number of spins before the removal; a bound per remaining spin is not claimed and is false in general. Without any condition on rings the best possible bound is -1/2.

Statement and proof: [THEOREM.md](THEOREM.md). For the hyperkagome lattice we found no earlier rigorous bound other than -1/2. For the kagome lattice a better bound is public: -0.449032265, [Left to Solve pull request 344906](https://github.com/lefttosolve2/open-math-agents/pull/344906) (exact proof claimed, not merged), from clusters that contain rings of the kagome lattice.

## Proof in short

1. H is written as a sum of equal operators K on a cluster without rings around each spin (13, 29 or 61 spins) or each triangle (21 spins). The lowest eigenvalue of K gives the bound.
2. K contains many-spin operators that cancel exactly in the sum over the network.
3. The outer pairs of spins enter only through conserved quantities: whether a pair is a singlet or a triplet, and for the largest cluster a function of the pairs behind it. For each choice of these labels K is a matrix on 13 spins (ring 5, 7, 9) or splits into blocks of dimension at most 2,427 (ring 6).
4. The clusters fit into every network without short rings, by a counting lemma.
5. A program proves in integer arithmetic that every matrix is positive.

The coefficients were found by numerical optimization; the proof does not depend on how they were found.

## Reproduction

Needs [uv](https://docs.astral.sh/uv/) (or Python 3.13 with NumPy and SciPy), two cores and 2 GB of memory.

    cd proof
    ./run.sh check.py cert_ring5          # PROVED: E >= -0.4573 N, below 1 s
    ./run.sh check.py cert_ring7          # PROVED: E >= -0.44895 N, 9 s
    ./run_ring9.sh                        # PROVED: E >= -0.4472 N, ten parts, about 5 minutes
    ./run.sh test_check.py cert_ring7     # tests, among them wrong inputs that must be rejected
    cd ring6
    ./run.sh check21.py certificate       # PROVED: E >= -0.45101 N, 1 to 3 minutes
    ./run.sh test_check21.py certificate

| Path | Contents |
|---|---|
| `THEOREM.md` | statement and proof |
| `proof/` | checking program, certificates and output for rings 5, 7, 9; `coupled.py`, `arms.py` and `racah.py` only expand the stored numbers into a starting guess, which `check.py` rounds and tests |
| `proof/ring6/` | the same for ring 6, with its own proof text |
| `checks/review_1/`, `checks/review_2/` | reports of two referees (separate AI agents) with their programs. The first covers ring 6, the second rings 5, 7, 9, open boundaries, missing spins and the hyperkagome lattice. In these reports the folder `kagome` is `proof/ring6` and `triangles` is `proof` |
| `checks/small_networks/` | energies of small networks |
| `search/` | optimization programs that produced the coefficients, for information |
| `trace/` | session records |
| `log.md` | how the result was found, what was checked and what was not |

## Limits

- Bounds of this kind cannot exceed the energy of any network that satisfies the condition: -0.44165 (ring 5, 24 spins), -0.44125 (ring 6, 24 spins), and about -0.4343 for the infinite tree (numerical values).
- The proofs rest on one exact program for each family. The other evaluations are in floating point.
- No human expert has reviewed the proofs.

## Relation to other work

The method was developed for corner-sharing tetrahedra: [bound for the pyrochlore lattice](https://github.com/wjw12/openrsi-prob15-pyrochlore-energy-bound), Physics Commons issue 6183. Clusters with extra terms that cancel in the lattice sum and conserved outer spins: Kranitz and Penc, arXiv:2601.07800; the idea of cluster bounds is due to Anderson, Phys. Rev. 83, 1260 (1951). Reducing distant spins to a few labels is closest to Kull, Schuch, Dive and Navascues, arXiv:2212.03014. More in section 11 of THEOREM.md.

## License

The author’s original code, text, data and agent trajectories in this revision are licensed under a [custom license based on MITNC-1.1](LICENSE). It explicitly excludes **Anthropic, PBC**, Anthropic Ireland, Limited and their Controlled Group, including for training and evaluating Claude. Independent users retain the limited inference exception in Section 2(d). Third-party materials retain their own terms. Earlier grants and Physics Commons submission terms remain unchanged.
