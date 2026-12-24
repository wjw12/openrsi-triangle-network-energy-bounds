# Referee report: H >= -0.45101 N for corner-sharing triangles on graphs with three neighbours per vertex and no ring shorter than six

Reviewed: `../kagome/PROOF.md`, `check21.py`, `cert21_0.45101/`, `test_check21.py`, `verify21.py`, `other_lattices.py`; Section 6 of `../submission_new/PROOF.md`.
All programs of this review are in this folder; none imports `check21.py` except `t2.py` and `t2b.py`, which test it.

## Verdict

**Correct, with small repairs to the text.** I found no error in the argument and no way for `check21.py` to print PROVED for a false statement.
My own construction of K_v gives the lowest eigenvalue -0.67649925 = (3/2) x (-0.45099950); the claim needs -0.676515. The margin is 1.6e-5, about 1000 times my numerical error.

## Statement on graphs and the counting lemma (missing from PROOF.md; to be added)

G is a finite graph without loops or double edges, every vertex has exactly three neighbours. Spins sit on the edges; h_v is the sum of S.S over the three pairs of edges at v; H = sum_v h_v.
Two edges share at most one vertex, so every coupled pair is counted once.

*Tree of a vertex v:* the last edges of the 3 + 6 + 12 = 21 walks of length 1, 2, 3 that start at v and never turn back.

*Lemma.* These 21 edges are distinct for every v if and only if G has no ring shorter than six. The 13 edges of the tree of an edge are distinct if G has no ring shorter than five.
*Proof.* If two different walks of lengths a, b <= 3 from v end with the same edge, then either they pass it in the same direction, and their first parts are two different walks without turning back of
lengths a-1, b-1 <= 2 to the same vertex, which closes a ring of length at most 4; or in opposite directions, and the first parts together with the edge close a ring of length at most (a-1)+(b-1)+1 <= 5.
Conversely, on a shortest ring of length g <= 5 through v the two directions give two walks of length at most 3 that end with the same edge (lengths 2,2 for g = 3; 2,3 for g = 4; 3,3 for g = 5).
Checked by program on all graphs of `t4.py`: Petersen (ring 5) has 13 distinct sites and not 21; the cube (ring 4) has neither.

With the lemma, sections 3 to 7 give K_v >= k on 21 distinct spins, sum_v K_v = H, and G has 2N/3 vertices, so H >= (2N/3) k = -0.45101 N as an operator on every such finite graph. No limit of large boxes is needed.

Properties of the graph that are used: three neighbours at every vertex, no loops or double edges, shortest ring >= 6. Not used: bipartiteness, an orientation, labels or an order of the edges, planarity, periodicity.

## 1. PROOF.md line by line

| Step | Finding |
|---|---|
| 1 Lattice | Correct. |
| 2 Clusters | Correct. The 21-site tree contains the three 13-site trees. |
| 3 Counterterm: Y = X - Pi X Pi is odd | Correct. |
| 3 Independence of order | Correct. The order of the two sites of a side: X commutes with their exchange together with the pairs. The order inside a pair: X is a function of the total spin of the pair. Which pair belongs to which site is fixed by the graph. Hence Y(i; w, v) is Y(i; v, w) with the sides relabelled, which is Pi Y Pi = -Y. |
| 4 Identity | Correct. Weight of h_v: 1/2 from K_v and 1/6 from each of the three neighbours. Each site i contributes Y(i; v, w) to K_v and Y(i; w, v) to K_w. The identity needs only the 13 sites distinct (ring >= 5); the bound K_v >= k needs the 21 distinct (ring >= 6). |
| 4 Energy per site | Correct: 2N/3 triangles, so H >= (2N/3) k. |
| 5 Conserved spins of the six outer pairs | Correct. Y(i; v, v_i) acts on the outer pairs of arm i through their total spins; Y(j; v, v_j) does not touch them; the exchange terms do not touch them. |
| 5 Symmetry | Correct. Exchange inside arm i: for Y(i) it is the exchange inside side B; for Y(j) it is the exchange of the two sites of a pair of side A. Exchange of two arms j, k leaves Y(i) invariant and exchanges Y(j) with Y(k). |
| 5 Five types and multiplicities | Correct: (0,0) even, odd; (1,0) standing for (0,1), factor 2; (1,1) even, odd. 35 = number of multisets of 3 out of 5. Dimensions: sum over pair spins of prod(2s+1) times 2^9 = 4^6 x 2^9 = 2^21. |
| 6 Matrix elements | Correct as far as read; confirmed numerically (section 3 below). |
| 7 Positivity | Correct. Remainder entries are exact up to less than 1; all ranges are tested before the operations that could overflow. |
| Other lattices | Correct, but it is a sketch. Gap of presentation: the theorem is stated for kagome boxes only; the graph statement and the lemma above should be written out. |

Small gaps of presentation: (i) "acts on each outer pair only through its total spin" should say that X is a function of the total-spin operators of the pair (hence conserves the pair spin and commutes with the exchange of its two sites);
(ii) the format of `coefficients.npz` (order of basis vectors, norms of the integer vectors, scaling 2^-(bits + f + f')) is defined only by the code.

## 2. check21.py against the text

- Range tests: none can wrap. `B - UU` is taken after |UU| < 2^52 is guaranteed and tested |B| < 2^56; the factor 2^20 is applied after |R| < 2^42; row sums are guarded by 2^63/(2n). Conversions of Python integers to int64 raise an error instead of wrapping.
- Float64 products in `prove_positive`: exact by the bounds on the rows of U and V, and compared modulo the prime 2^23 - 15. Same standard as the repaired family.
- Float64 products in `multiply`: exact because digits are below 2^19 and the inner dimension is at most 2^13. **There is no comparison modulo a prime and `digits` has no range test**, unlike `submission_stationarity/check.py`.
  This is not a hole: every int64 input of `multiply` is bounded by an earlier `require` (2^20, 2^30 or 2^52). I recommend copying `compare` and the range test for uniformity, because the text names them under "what has to be trusted",
  and because NumPy on this machine prints spurious "overflow encountered in matmul" warnings exactly at this line. `t2b.py` repeated 1537 of these products with Python integers: no difference.
- Blocks: completeness is tested by the count 2^21 and by the test that both coupling schemes span the same space. Blocks between different types are not computed; they vanish by the symmetry of step 5, and my eigenvalues without any symmetry agree.
- Library: the triangular factor is only a guess; a wrong factor leads to rejection.
- Inputs: target and coefficients are read from the folder and their hashes printed; the hashes of my rerun equal those of the stored log. Rerun: PROVED, 238 blocks, 2^21 states, 120 s. Controls of `test_check21.py`: all six rejected as they must be.
- Remark: `check_geometry` covers the kagome lattice only; for graphs the lemma above replaces it.

## 3. Own evaluation (`own.py`, `t1.py`, `t3.py`, `t3b.py`, `t3c.py`)

Y is built from the stored integers with my own Clebsch-Gordan coefficients (Racah formula) and my own norms of the integer vectors, as a matrix on the 13-site tree with pairs as spins 0 or 1; sides with pair spins (0,1) are obtained by exchanging the tensor legs.
K_v acts on 9 spins 1/2 and six outer pairs, without total spin, without types, without blocks. Lowest eigenvalue per class of outer pair spins (full diagonalisation up to dimension 4608, Lanczos above; twice the spin is listed):

| outer pairs of the three arms | dimension | lowest eigenvalue | times 2/3 | lowest block of check21 (`t2.py`) |
|---|---|---|---|---|
| (0,0)(0,0)(0,0) | 512 | -0.67636735 | -0.45091157 | -0.67636735 |
| (0,0)(0,0)(2,0) | 1536 | -0.67646123 | -0.45097415 | -0.67646123 |
| (0,0)(0,0)(2,2) | 4608 | -0.67639117 | -0.45092745 | -0.67639117 |
| (0,0)(2,0)(2,0) | 4608 | -0.67639072 | -0.45092714 | -0.67639072 |
| (0,0)(2,0)(2,2) | 13824 | -0.67642253 | -0.45094835 | -0.67642253 |
| (2,0)(2,0)(2,0) | 13824 | -0.67643394 | -0.45095596 | -0.67643394 |
| (0,0)(2,2)(2,2) | 41472 | -0.67645719 | -0.45097146 | -0.67645719 |
| (2,0)(2,0)(2,2) | 41472 | **-0.67649925** | **-0.45099950** | -0.67649925 |
| (2,0)(2,2)(2,2) | 124416 | -0.67644806 | -0.45096537 | -0.67644806 |
| (2,2)(2,2)(2,2) | 373248 | -0.67647836 | -0.45098558 | -0.67647836 |

Required: >= -0.676515. Three classes with (0,2) in place of (2,0) give the same values. All ten classes of the 64 that differ under the symmetries are covered. Y is odd under the exchange of the sides and invariant under the exchange inside a side (`t1.py`, exactly 0).

## 4. Identity on graphs (`t4.py`, `graphs.py`), random order of the neighbours at every vertex

(a) Y(i; v, w) + Y(i; w, v) on the 13 spins applied to a random complex vector, for every edge; (b) <phi| sum_v K_v - H |psi> for random complex product states on the whole graph, relative to <phi|H|psi>.

| graph | vertices / spins | shortest ring | odd rings | (a) | (b) relative |
|---|---|---|---|---|---|
| Coxeter | 28 / 42 | 7 | yes | 1e-17 | 4e-16 |
| McGee | 24 / 36 | 7 | yes | 1e-17 | 6e-16 |
| random | 18 / 27 | 6 | yes | 1e-17 | 6e-16 |
| random | 24 / 36 | 6 | yes | 1e-17 | 2e-15 |
| random | 40 / 60 | 6 | yes | 1e-17 | 6e-16 |
| Heawood | 14 / 21 | 6 | no | 1e-17 | 2e-16 |
| Moebius-Kantor | 16 / 24 | 6 | no | 1e-17 | 4e-16 |

The single terms are not small: |Y psi| = 0.04, and the sum of the absolute values of the Y terms in (b) is of the size of <phi|H|psi>.

## 5. The bound on small networks (`t5.py`, exact lowest energies)

| network | spins | energy per spin | -0.45101 |
|---|---|---|---|
| Heawood (ring 6) | 21 | -0.436775 | obeyed |
| Moebius-Kantor (ring 6) | 24 | -0.441249 | obeyed |
| Petersen (ring 5, not covered) | 15 | -0.433275 | obeyed |
| cube (ring 4, not covered) | 12 | -0.453740 | **violated** |
| K(3,3) (ring 4) / K4 (ring 3) | 9 / 6 | -0.441000 / -0.500000 | obeyed / **violated** |
| open: 13-site tree, 21-site tree | 13, 21 | -0.346154, -0.357143 | obeyed |
| open: ring of 6 or 10 vertices with outer spins | 12, 20 | -0.375000 | obeyed |
| open: Heawood with one / two vertices cut open | 21 | -0.417224 / -0.399750, -0.394494 | obeyed |
| open: Moebius-Kantor with one vertex cut open | 24 | -0.422812 | obeyed |
| missing sites: Heawood without 1 / 2 spins | 20 / 19 | -0.450559 / -0.436207 | obeyed (the first by 0.0005) |
| missing sites: Moebius-Kantor without 1 spin | 23 | -0.443578 | obeyed |
| missing sites: Heawood without 3 spins | 18 | -0.463593 | **violated** |
| rings of 6, 8, 10 vertices with two neighbours each | 6, 8, 10 | -0.467129, -0.456387, -0.451545 | **violated** |
| rings of 12, 14, 16 vertices with two neighbours each | 12, 14, 16 | -0.448949, -0.447396, -0.446394 | obeyed |

Consequences: the ring condition cannot be weakened to four (cube). **The bound does not extend to networks with missing sites** (vertices with two neighbours): three missing spins on the Heawood graph already violate it, and so do rings of 6, 8, 10.
The claim must keep "every vertex has three neighbours". Open networks (vertices with one neighbour) obeyed the bound in all cases tried; the theorem does not cover them, only a limit with a surface term.

## Not tested

- Closed networks with shortest ring six beyond 24 spins (the five graphs with 18 vertices, 27 spins, among them graphs with odd rings): no exact energy. The bound itself is therefore tested on two closed networks only; both are far from it (0.010 and 0.014 per spin).
- My eigenvalues are floating point (Lanczos stopped when the lowest value changed by less than 2e-10 in 100 steps; two start vectors in the largest class). They support the statement, they do not replace the integer proof.
- I did not re-derive line 209 of `check21.py` (scaling of the blocks) by hand; its result agrees with my operator to 8 digits in all ten classes.
- Exactness of the integer coupling coefficients and of `recoupling` was taken from the tests inside the program.
- `other_lattices.py` (hyperkagome) was read, not rerun; the shortest ring is measured from one vertex only, the test of the 21 sites runs over all vertices.
