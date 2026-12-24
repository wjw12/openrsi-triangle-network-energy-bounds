# Referee report: bounds for shortest ring five, seven and nine, open boundaries, missing sites

Reviewed: `../triangles/THEOREM.md` sections 2 and 5 to 8, `check.py`, `test_check.py`, `cert_ring5`, `cert_ring7`, `cert_ring9`, `run_ring9.sh`.
All programs of this review are in this folder. Code from `../triangles` is used in two places only: `dump.py` calls `coupled.guess` to decode the stored numbers into raw nine-spin matrices, and `t2.py` imports `check.py` in order to test it.
Everything else (`own.py`: Y, K_e, list of label choices; `ident.py`: identities on real spins; `ed.py`; `g.py`; `t6.py`; `t7.py`) is written from the text.

## Verdict

| Claim | Verdict |
|---|---|
| H >= -0.4573 N, no ring shorter than five (`cert_ring5`) | correct |
| H >= -0.44895 N, no ring shorter than seven (`cert_ring7`) | correct |
| H >= -0.4472 N, no ring shorter than nine (`cert_ring9`) | correct, with a small repair to the way the ten-part run is recorded |
| Theorem 2, open boundaries | correct |
| Theorem 3, missing sites, N counted before the removal | correct |
| Hyperkagome: shortest ring ten, periodic boxes with L >= 3 | correct, wording of one sentence to be repaired |

I found no error in the argument and no way for `check.py` to print PROVED for a false statement. The repairs below concern presentation and the robustness of the ring-nine run.

## Problems, by severity

No serious problem. Small ones:

1. **Ring nine has no single run that prints PROVED.** The proof is ten runs of `check.py` plus the line that `run_ring9.sh` appends. `check.py` accepts a part number outside the range: part `1540/1540` examines 0 matrices and prints "part 1541 of 1540 passed" (`t2.log`). With the script as supplied nothing is missed: my rerun gave ten parts of 154 label choices, 10780 matrices, with the hashes of the stored log. Repair: reject part numbers outside the range, and either do one complete run for the record (9 minutes) or let a program count the label choices of the ten outputs.
2. **Margin of ring nine is 4.2e-8** (label choice 1,1,1,1,1,1,1,2: lowest eigenvalue -0.4471999583). Ring seven: 4.9e-6. Ring five: 1.0e-5. The arithmetic is exact, so this is not an error, but the stated -0.4472 leaves no room for any change of the coefficients.
3. **Section 6 does not say for which labels (Y1) and (Y2) are tested.** `check.py` tests them for labels in sorted order and S^z > 0. For other orders Y is *defined* by renaming the places (`Counterterm.on`), as the text says only for S^z < 0. This is sound, because the tests cover exactly the exchanges that leave a sorted label set unchanged. One sentence should be added. Numerically (Y1) and (Y2) hold for all orders (`t1.log`).
4. **Lemma (b), "the rest is as in (a)"** skips one case: two walks that start with e in opposite directions. Argument to add: in the tree formed by the two walks, removing e separates the two sides; each walk stays on its side after e, so a common last edge can only be e itself, and that walk is counted once.
5. **Hyperkagome sentence.** "One step has length sqrt 8" is the distance between neighbouring sites along the ring (or between vertices in the embedding of `lattices.py`); between the centres of the real triangles it is 3.13. The conclusion stands. A sharper and simpler argument: a step moves by at most 2 units along any axis, so a ring around a box of side 8L needs at least 4L steps (8 for L = 2, which occurs; 12 for L = 3).
6. **Comparison of matrix products modulo 2^23 - 15**: an error that is a multiple of this prime is not noticed (`t2.log`). The text already calls it a test and not a proof. What remains trusted is that the numerical library multiplies integers below 2^52 correctly.
7. **Scope of Theorems 2 and 3.** Theorem 2 covers spins with a free end, not triangles with only two sites; those are Theorem 3. Theorem 3 is stated for networks of Theorem 1, but its argument works equally for the open networks of Theorem 2. Worth one sentence each.
8. The printed hashes cover `check.py` and `coefficients.npz`, not `certificate.json`; the target is printed, the label table is not. Harmless (every valid table gives a valid proof and the ring length is derived from the table by the program), but printing the table costs nothing. The format of `coefficients.npz` is defined only by `coupled.py` and `arms.py`; this does not matter for the proof, because any guess is admissible.

## 1. Text, line by line

| Step | Finding |
|---|---|
| Section 2, table | Correct: 3(2^(k+1) - 1) = 9, 21, 45, 93; 2^(k+3) - 3 = 13, 29, 61; ring lengths 2k + 2 and 2k + 3. |
| Lemma (a), walks and last edges | Correct. The last edges of the walks of at most k + 1 steps are exactly S_k(v): an edge at a vertex x with d(x) <= k is the last edge of the shortest path to x or of that path plus one step. |
| Lemma (a), no short ring implies distinct | Correct. At most 2k + 1 edges, connected, hence a tree; a walk without turning back in a tree is the unique path; the two cases (same end, opposite direction) both contradict. |
| Lemma (a), converse | Correct. Lengths (r+1)/2 twice for odd r, r/2 + 1 and r/2 for even r <= 2k; both at most k + 1. |
| Lemma (b) | Correct. Count 1 + 2(2^(k+2) - 2) = 2^(k+3) - 3; the last edges are exactly T_k(e); at most 2k + 2 edges. Gap of presentation: problem 4. |
| Section 5, labels | Correct. t(c) is the spin of the pair behind c; the label is a symmetric function of t(c) and the two pair spins one level further out. All these pairs are disjoint in the tree, so their projectors commute. The table of `cert_ring9` is the one described: for t = 0 "exactly one triplet behind", for t = 1 "two triplets behind". |
| Are the label spins distinct from the nine? | Yes. They lie in S_3(v) minus S_1(v) (S_2(v) minus S_1(v) for two labels), and S_3(v) is part of T_3(e), which has 61 distinct sites if no ring is shorter than nine. Tested on real graphs: `ident.py` asserts 9, 21, 45 distinct spins at every vertex used; it fails on the Petersen graph for two labels and on the McGee graph for four, as it must. |
| Y(v; e) is one operator | Correct. The label of a site depends on the site and on the triangle from which it is reached, not on e. Y[...] acts on the nine spins, the projectors on other spins; the sum over labels of the projectors is 1. Independence of the order of sites follows from (Y1). |
| (Y2) as an identity of operators | Correct. The three terms use the same nine spins and the same six labels, so (Y2) for each label set gives the identity. Tested on real spins, section 4 below. |
| l(b_1) inside K_e | Correct. t(b_1) is the spin of the two sites c, c' behind b_1, which are among the 13; t(c) and t(c') follow from l(c), l(c'). So l(b_1) = f(t(b_1); t(c), t(c')) is fixed by P_t(b_1) on the 13 spins and by the labels of the c's. |
| "everything commutes as needed" | Correct as far as needed. Y(v; e) contains P_t(b_1), which does not commute with Y(w; e) (this acts on c, c'). Nothing requires it: only that K_e commutes with the labels of the eight c's, which live outside the 13 spins. |
| Reduction to 13 spins | Correct. For fixed labels of the eight c's, Y(v; e) = sum over (s, t) of Y[f(s; .), f(t; .); ...] times P_s(b_1) P_t(b_2). |
| Label choices up to symmetry | Correct. The symmetry group of the tree (exchange inside a pair, of the two arms of a side, of the two sides; order 128) acts as on nested unordered pairs: 10 pairs, 55 sides, 55 x 56 / 2 = 1540. For two labels 21, for one label 1. My own enumeration of all 4^8 choices gives the same 1540 representatives (`t2.log`). |
| Sum (2) | Correct. h_v has weight 3 x 1/3; the counterterms at v cancel by (Y2); N edges. |
| Section 6 | Correct. See problem 3. |
| Section 7, construction | Correct. z_i is not 1 (case m = 1) and has order three, so a, a z_i, a z_i^2 are three different copies and every free end lies in exactly one new vertex. G' has three different neighbours at every vertex and M N spins. |
| Section 7, rings | Correct. A ring through new vertices changes the copy at each of them, so m >= 2; it enters and leaves a copy through different boundary spins (a ring has no repeated edge), so each visit has at least two edges and consecutive indices differ, also the last and the first. The product is 1, so m > (g - 1)/2 and the length is at least 2m >= g. |
| Section 7, existence of F | Correct. The products are reduced words of the free product, hence not 1; free products of finite groups are residually finite (they have a free subgroup of finite index); finitely many elements can be kept away from 1 in one finite quotient. Not re-proved here; examples in section 5 below. |
| Section 7, energy | Correct. The averaged state has zero mean spin at every site, the new couplings join different copies. |
| Section 8 | Correct. |

## 2. `check.py` against the text

- **Positivity.** For the exact matrix 2^44 x 3 (K_e - target) = B + (a diagonal part in [0, 1)), the program shows B x 2^20 = (U + V 2^-20)(U + V 2^-20)^T x 2^20 + T with T = R - (fraction in [0, 1) per entry). The test d - sum |R| > n + 2^20 makes T strictly diagonally dominant. The factor from the library is only a guess. Correct.
- **Range tests.** |B| < 2^56 before the conversion; row sums of U^2 and n max V^2 below 2^52, so every product and every partial sum in `U @ U.T`, `U @ V.T`, `V @ V.T` is an integer below 2^52 and exact in float64 in any order of summation; |B - UU| < 2^42 before the shift by 2^20; then |R| < 2^62 + 2^53 + 2^32 < 2^63; row sums guarded by 2^63/(2n). The counterterm: |G| < 2^46, at most 16 summands, 3M - A below 2^54; `ct.size < 2^50` is required before use. No operation can wrap.
- **Factors.** 3Y is stored in units of 2^-42 and enters with the four exchange combinations without the factor 1/4 of the two projectors; this gives units of 2^-44. S.S = exchange/2 - 1/4 gives 2^43 and 2^42. The shift is floor(-3 target 2^44) from an exact fraction. Correct. As numbers, the matrices of `check.py` equal my K_e to 7e-12 for 2 + 27 + 36 label choices and 7, 9, 12, 6 spins up (`t2.log`).
- **S^z sectors.** 7 to 13 spins up are examined. The others are the images under the reversal of all spins, because Y for fewer than 5 spins up is defined by it and the projectors and couplings are invariant. My Y commutes with the total spin (1.8e-16), and in all 1562 label choices the sector with 7 spins up has the lowest eigenvalue.
- **Label choices.** `patterns` gives 1, 21, 1540; identical to my list.
- **Sharpness.** For the worst label choice of each certificate, a target 1e-9 above my lowest eigenvalue is rejected and 1e-9 below is accepted (`t2.log`). Coefficients times 0.999 or -1: rejected.
- **Ten parts.** Problem 1.
- **Inputs.** Hashes of `check.py` and the three coefficient files equal those in the stored outputs. Rerun in this folder: PROVED for ring five and seven, ten parts passed for ring nine (`check_rerun_*.log`).

## 3. Own evaluation of K_e (`own.py`, `k13.py`)

Y is built from the raw matrices by the rule of section 6 (symmetric part, sum over the exchanges that keep the labels, minus one third of the sum over the three special arms) and K_e on 13 spins by section 5. Lowest eigenvalue by dense diagonalization in every sector with 7 to 13 spins up.

| Certificate | Label choices | Lowest eigenvalue | Target | Margin |
|---|---|---|---|---|
| ring five | 1 of 1 | -0.4572900000 | -0.4573 | 1.0e-5 |
| ring seven | 21 of 21 | -0.4489450861 (labels 0,0,0,0,0,0,0,1) | -0.44895 | 4.9e-6 |
| ring nine | 1540 of 1540 | -0.4471999583 (labels 1,1,1,1,1,1,1,2) | -0.4472 | 4.2e-8 |

Ring nine: eight label choices lie within 1e-6 of the target. Label choices outside the list (235 of ring seven, 147 random ones of ring nine) have the eigenvalue of their representative (`t3.log`). Numerical error about 1e-11.

## 4. Identities on real spins (`ident.py`)

Matrix elements between two random complex product states, computed spin by spin (no state vector); the order of the two other sites of v and inside every pair is random. "Sum" is Y(v; e) + Y(v; a_1) + Y(v; a_2).

| Certificate | Network | Result |
|---|---|---|
| ring five | Petersen (15 spins), Heawood (21), McGee (36), hyperkagome L = 3 (324) | sum below 8e-14 at all vertices (single terms up to 86); sum of K_e equals H to 8e-14 |
| ring seven | McGee (36), Tutte-Coxeter (45), Heawood (21), hyperkagome L = 3 (324) | sum below 1e-12 at all vertices (single terms up to 230); sum of K_e equals H to 1e-12 |
| ring nine | Tutte 12-cage (189 spins), 4 vertices; hyperkagome L = 3, 3 vertices; each with all 45 spins of the star | sum below 8e-14 (single terms up to 3.1) |

Control: with the labels of two arms exchanged by mistake the sum is 0.79 and the difference to H is 1.2 (`control.log`).

## 5. Networks with exactly known energies (`ed.py`, `t7.py`)

- Closed, no ring shorter than five: Petersen -0.433275; two networks with 12 triangles, lowest -0.441636; seven with 14 triangles, lowest -0.437759; Heawood -0.436775; Moebius-Kantor (24 spins) -0.441249. All above -0.4573 and -0.45101; smallest distance 0.0098.
- Open (Theorem 2): trees with 3, 9, 13, 21 spins (-0.250 to -0.357); one ring of 5, 7, 9, 10, 11 triangles with its outer spins (-0.375 exactly); parts of the Heawood, McGee, Tutte-Coxeter graphs and of the Tutte 12-cage with 20 to 22 spins; Petersen and Heawood without one triangle (-0.409, -0.417). All obey their bound by at least 0.03.
- Missing sites (Theorem 3): Petersen and Heawood without 1 to 4 spins, rings of 9, 10, 12 triangles without the outer spins. With N before the removal the bound always holds. Per remaining spin it fails: Petersen without 3 spins -0.464731, Heawood without 3 spins -0.463593, ring of 10 sites -0.451545 (below -0.4472).
- Construction of section 7, built explicitly: for commuting groups of order 27, 81, 243 and six groups of permutations of order 360 to 20160, the shortest ring between copies is exactly twice the length of the shortest product that equals 1 (8, 12, and at least 14). One group of order 2520 has no such product of up to five factors, which is what ring nine needs for three boundary spins.
- Counting lemma: both parts, k = 1, 2, 3, on 311 graphs with shortest ring 3 to 12.

## 6. Hyperkagome from coordinates (`t6.py`)

Built from the pyrochlore lattice by removing one site of every tetrahedron (24 ways with a cubic cell: 16 give kagome layers, 8 the hyperkagome network). Same network as `lattices.py` (isomorphism test, L = 2 and 3).

| Box | Sites | Shortest ring | Bound that applies |
|---|---|---|---|
| L = 1 | 12 | 4 | none |
| L = 2 | 96 | 8 (around the box) | -0.44895 |
| L = 3 | 324 | 10 | -0.4472 |
| L = 4 | 768 | 10 | -0.4472 |

For L = 3 every site has trees of 13, 29, 61 distinct sites. The condition L >= 3 is needed and sufficient.

## Not tested

- The sum of K_e = H for ring nine over a whole network (it would take hours); only the vertex identity on 45 real spins at 7 vertices, which is the only non-trivial part.
- The bounds for ring seven and nine on closed networks with exact energies: the smallest ones have 36 and 87 spins. For these rings only open networks and networks with missing sites were computed, and they are far from the bounds.
- 147 of the 63996 ring-nine label choices outside the list; the rest rely on the symmetry argument.
- `coupled.py`, `arms.py`, `racah.py` and the optimizer were not read; they only supply a guess.
- The theorem on residual finiteness is taken from the literature.
- The certificate for shortest ring six and the statements of sections 9 to 11.
