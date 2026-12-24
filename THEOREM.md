# Energy bounds for all networks of corner-sharing triangles without short rings

Labels: **proved**, floating point, estimate, guess. All energies are per spin, J = 1.

## 1. Statement

A *network* is a finite simple graph G in which every vertex has three neighbours. Every edge carries a spin 1/2. All pairs of edges that share a vertex are coupled:

    H = sum_v h_v,    h_v = S_e.S_f + S_f.S_g + S_g.S_e    for the edges e, f, g at the vertex v.

Vertex = triangle, edge = site; every site lies in exactly two triangles. G has n vertices and N = 3n/2 edges (spins). A *ring* is a closed path without repeated vertices; its length is the number of triangles in it.

**Theorem 1 (proved).** If G has no ring shorter than g, then H >= -c(g) N as an operator, with

| shortest ring g at least | bound -c(g) | tree used | certificate | exact check |
|---|---|---|---|---|
| 5 | -0.4573 | 13 sites | `proof/cert_ring5` | `proof/check.py`, below 1 s |
| 6 | -0.45101 | 21 sites | `proof/ring6/certificate` | `proof/ring6/check21.py`, 3 minutes |
| 7 | -0.44895 | 29 sites | `proof/cert_ring7` | `proof/check.py`, 9 s |
| 9 | -0.4472 | 61 sites | `proof/cert_ring9` | `proof/check.py`, 5 minutes in ten parts (`proof/run_ring9.sh`) |

For g = 3 the bound is -1/2 (one triangle), and it is reached by the complete graph with four vertices.

G need not be a lattice, bipartite, connected or symmetric, and no property of the state is assumed: the inequality holds for every state, not only for the ground state.

**Corollary, hyperkagome lattice (proved).** Its shortest ring has ten triangles, so its ground-state energy per site is at least -0.4472, for the infinite lattice and for every periodic box in which no ring around the box is shorter than nine (boxes of L x L x L cubic cells with L >= 3: in units of 1/8 of the cell the box has side 8L, and one step from a triangle to a neighbouring one moves its centre by at most 2 units along each axis, so a ring around the box needs at least 4L >= 12 steps). The kagome lattice (shortest ring six) only gets -0.45101 from this theorem. A better bound that is special to it, -0.449032265, is claimed in [Left to Solve pull request 344906](https://github.com/lefttosolve2/open-math-agents/pull/344906) (not merged).

**Theorem 2, open boundaries (proved from Theorem 1).** The same bounds hold if some spins belong to one triangle only. N counts all spins.

**Theorem 3, missing sites (proved from Theorem 1).** If some spins are removed from a network of Theorem 1, the ground-state energy is at least -c(g) N, where N is the number of spins before the removal. Per remaining spin the bound is false in general (section 8). The same holds for networks of Theorem 2. A triangle that has lost a site falls under this theorem, not under Theorem 2.

## 2. The trees and the counting lemma

For a vertex v let S_k(v) be the set of edges with an end at distance at most k from v; for an edge e = vw let T_k(e) = S_k(v) + S_k(w) (union). In a tree of triangles they have

| tree | S_1 | T_1 | S_2 | T_2 | S_3 | T_3 | S_4 |
|---|---|---|---|---|---|---|---|
| spins | 9 | 13 | 21 | 29 | 45 | 61 | 93 |
| triangles | 4 | 6 | 10 | 14 | 22 | 30 | 46 |
| triangles in the longest row | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| shortest ring needed | 4 | 5 | 6 | 7 | 8 | 9 | 10 |

In general |S_k| = 3 (2^(k+1) - 1) and |T_k| = 2^(k+3) - 3.

**Lemma.** Let G have three neighbours at every vertex.
(a) |S_k(v)| = 3 (2^(k+1) - 1) for every v if and only if no ring is shorter than 2k + 2.
(b) |T_k(e)| = 2^(k+3) - 3 for every e if and only if no ring is shorter than 2k + 3.

*Proof.* (a) Consider the walks from v that never turn back, with m = 1, ..., k + 1 steps. There are 3 * 2^(m-1) of them for each m, together 3 (2^(k+1) - 1), and their last edges are exactly the edges of S_k(v). So the number in (a) is reached if and only if two different walks never have the same last edge.
Suppose two different walks have the same last edge xy. The edges of both walks together are at most 2k + 1, and they form a connected graph. If G has no ring of length up to 2k + 1, this graph is a tree. In a tree there is exactly one walk without turning back from v to each vertex, the shortest path. If both walks end at y, they are therefore equal. If one ends with x -> y and the other with y -> x, the distances from v satisfy
d(y) = d(x) + 1 and d(x) = d(y) + 1. Both are contradictions.
Conversely, let v lie on a ring of length r <= 2k + 1. Go round it in both directions: with (r+1)/2 steps each if r is odd, with r/2 + 1 and r/2 steps if r is even. These are two different walks of at most k + 1 steps with the same last edge.
(b) Take the walks that start with e, in either direction, followed by 0 to k + 1 steps; the walk e itself is counted once. There are 1 + 2 (2 + 4 + ... + 2^(k+1)) = 2^(k+3) - 3 of them. Two walks together have at most 1 + 2 (k+1) - 1 = 2k + 2 edges. Two walks that start with e in opposite directions cannot have the same last edge in a tree, unless both are e itself: removing e separates the tree into two parts, and each walk stays in its own part. The rest is as in (a). QED

## 3. Shortest ring six: what the certificate supplies

On the abstract 21-site tree S_2(v), with the sites 1, 2, 3 of v and the neighbours v_1, v_2, v_3 of v:

- (C0) an operator Y(e; v, w) on the 13-site tree T_1(e), e = vw, that does not change if the two other sites of v are exchanged together with the pairs behind them, or the two other sites of w, or the two sites in a pair, and with Y(e; v, w) + Y(e; w, v) = 0;
- (C1) K_v = h_v/2 + (h_{v_1} + h_{v_2} + h_{v_3})/6 + sum_i Y(i; v, v_i) >= k with k = (3/2) (-0.45101).

[proof/ring6/PROOF.md](proof/ring6/PROOF.md) with `proof/ring6/check21.py` proves (C0) and (C1) in integers.

## 4. Shortest ring six: proof

By part (a) of the lemma with k = 2, S_2(v) is for every vertex v a copy of the abstract tree with 21 distinct sites, and T_1(i) lies in it for the three edges i at v. The copy is unique up to the order of the arms and the orders inside them. By (C0), Y(e; v, w) does not depend on these orders: it is one well-defined operator on the spins of T_1(e) for every *directed* edge. So no labelling of
the network is needed. This is where bipartiteness, an edge colouring or a symmetry of G could have entered.

Sum K_v over all vertices. h_v occurs with weight 1/2 in K_v and with weight 1/6 in K_w for its three neighbours w, together 1. For an edge e = vw, Y(e; v, w) occurs once, in K_v, and Y(e; w, v) once, in K_w; their sum is zero. So

    sum_v K_v = H                                                                                     (1)

as an identity between operators on N spins. By (C1), K_v >= k on the 21 spins of S_2(v), hence on all spins, and H >= n k = (2N/3)(3/2)(-0.45101) = -0.45101 N. QED

*Where the ring length is used.* A ring of length six or more may close outside S_2(v) or at its edge: in a six-ring v a c x d b the edges c x and x d belong to S_2(v), are different, and share the vertex x. Their coupling is part of h_x. It is absent from K_v and is counted elsewhere; (1) is not affected.

*Is the condition exact?* For this proof yes: with a ring of five or fewer triangles some tree has fewer than 21 distinct sites (lemma), and K_v is then not the operator of the certificate. For the statement itself see section 9.

## 5. Shortest ring five, seven and nine: the counterterm

One construction gives three bounds. The operators act on few spins in full detail and on the spins further out only through *labels*.

**Pairs and labels.** Take a site c that is reached from one of its triangles. The other triangle of c has two more sites, the *pair behind c*. Let P_0(c) = 1/4 - S.S' and P_1(c) = 3/4 + S.S' be the projectors on total spin t(c) = 0 and 1 of this pair. A *label* of c is a function of commuting pair spins,

    l(c) = f(t(c); t(d), t(d')),    d, d' = pair behind c,    f(t; p, q) = f(t; q, p),

and l(c) determines t(c). Three cases:
- one label: nothing is recorded (shortest ring five);
- two labels: l(c) = t(c) (shortest ring seven);
- four labels (shortest ring nine): t(c), and whether t(d) + t(d') is 1 (if t(c) = 0) or whether t(d) + t(d') is 2 (if t(c) = 1).

**The operator Y(v; e).** Let e, a_1, a_2 be the sites of v, e the special one. Let x, x' be the pair behind e (seen from v) and c_i, c_i' the pair behind a_i. Y(v; e) acts on these nine spins in any way that depends on the six labels of x, x', c_1, c_1', c_2, c_2':

    Y(v; e) = sum over labels  Y[l(x), l(x'); l(c_1), l(c_1'); l(c_2), l(c_2')] (nine spins) * (projectors on the labels).

The spins that define the labels are not among the nine, so everything commutes as needed. Required:
- (Y1) the 512 x 512 matrices Y[...] are real, symmetric, conserve S^z, commute with the reversal of all spins, and are carried into each other by the exchange of the two sites of a pair (with their labels) and by the exchange of a_1 and a_2 (with their pairs and labels);
- (Y2) Y(v; e) + Y(v; a_1) + Y(v; a_2) = 0.

**The operator K_e.** For an edge e = vw

    K_e = (h_v + h_w)/3 + Y(v; e) + Y(w; e).

Its spins are e; the two other sites a_1, a_2 of v and b_1, b_2 of w; the eight sites c behind these four; and what is needed for the labels of the c's. These are the trees T_1(e), T_2(e), T_3(e) with 13, 29 and 61 sites for the three cases. In Y(v; e) the pair behind e is b_1, b_2; the label l(b_1) is f(t(b_1); t(c), t(c')) with c, c' the pair behind b_1, and t(c), t(c') are known from l(c), l(c').

**Reduction to 13 spins.** K_e commutes with the projectors on the labels of the eight sites c. For fixed labels it is a matrix on the 13 spins e, a, b, c: Y(v; e) is Y[...] on nine spins times the projectors P_t(b_1) and P_t(b_2), which act on the c's behind b_1 and b_2; Y(w; e) likewise. So K_e >= k holds if and only if each of these 2^13-dimensional matrices is >= k, one for every choice of the eight labels. Choices that differ by a symmetry of the tree give the same matrix up to the order of the spins, by (Y1).

**Proof of Theorem 1 for g = 5, 7, 9.** By part (b) of the lemma with k = 1, 2, 3 the tree of every edge has 13, 29, 61 distinct sites, so K_e is well defined and K_e >= -c(g) by the certificate. By (Y1) Y(v; e) does not depend on the order of the sites. In sum_e K_e every h_v occurs for the three edges at v, with weight 3 * 1/3 = 1, and the counterterms at v add up to Y(v; e) + Y(v; a_1) + Y(v; a_2) = 0. So

    sum_e K_e = H                                                                                     (2)

and H >= -c(g) N, because there are N edges. QED

With labels one level further out the same 13 spins give a bound for shortest ring 11, 13, ...; these were not computed.

## 6. What `check.py` proves

Everything is done with integers in the product basis; the total spin is not used.
1. *Counterterm.* A matrix X is guessed in floating point from the stored numbers, rounded to multiples of 2^-42, made symmetric and summed over the exchanges that leave its labels unchanged. 3Y = 3X - (sum of X over the three choices of the special site, with the places renamed). (Y1) and (Y2) are then tested on the finished integer matrices for all sorted labels and S^z > 0. Y for labels in another order is defined by renaming the places, and Y for S^z < 0 by the reversal of all spins, so (Y1) and (Y2) hold there, too.
2. *Matrix.* 2^44 * 3 K_e is an integer matrix: S.S' = (exchange)/2 - 1/4 and P_t = (1 +- exchange)/2. It is built for every choice of labels up to symmetry and for S^z = 1/2, ..., 13/2 (dimensions 1716, 1287, 715, 286, 78, 13, 1).
3. *Positivity* of K_e - (target): as in `proof/ring6/PROOF.md`, step 6 (rounded triangular factor, exact remainder, strict diagonal dominance, range tests; matrix products compared modulo a prime with a fixed random vector). The last comparison protects against a wrong matrix product of the numerical library; it is a test, not a proof. The rest is exact.
A wrong guess can only lead to rejection.

## 7. Proof of Theorem 2

Now G has vertices with three edges and vertices with one edge (the free ends of the s > 0 boundary spins, h = 0). No ring is shorter than g. Take M copies of G and join the free ends in groups of three, taken from three different copies; each group becomes a vertex. The result G' has three neighbours at every vertex and M N spins.

*G' can be chosen without rings shorter than g*, for every g. Let F be a finite group with elements z_1, ..., z_s such that no product of m <= (g-1)/2 factors z_i or z_i^-1, in which neighbouring factors (and the last and the first, if m > 1) have different indices, equals 1, and z_i^3 = 1. The copies of G are the elements a of F. For every i and a, the free ends number i of the copies a, a z_i, a z_i^2 are joined in one new vertex.
A ring of G' that is not inside one copy visits m copies one after the other. It enters and leaves each visit through different boundary spins, so each visit has at least two edges and the length is at least 2m. Going from copy to copy through a free end number i multiplies by z_i or z_i^-1, so the product of these m factors is 1, and neighbouring indices differ. Hence m > (g-1)/2 and the length is at least g.
*F exists:* in the free product of s cyclic groups of order three with generators z_i none of these products is 1 (normal form). Free products of finite groups are residually finite, so there is a finite quotient in which none of these finitely many products becomes 1. QED

(If a spin has two free ends, it is an isolated spin and can be dropped, since the bound is negative.)

*Energy.* Let rho be the ground state of G, averaged over rotations of all spins. It has energy E(G), and all spins have zero average. In the product state of the M copies the couplings at the new vertices are between spins of different copies, so their expectation value is zero, and E(G') <= M E(G). Theorem 1 gives E(G') >= -c(g) M N. QED

## 8. Proof of Theorem 3

Take the ground state of the network with missing spins and put every missing spin in the completely mixed state, independent of the rest. All couplings to missing spins have expectation value zero, so this state of the complete network has the energy of the diluted one, and Theorem 1 applies. QED

N must be the number before the removal: the Heawood graph (ring six) without three spins has -0.463593 per remaining spin, below -0.45101 (floating point, `checks/review_1/REVIEW.md`). A triangle that has lost a site is a vertex with two neighbours, and Theorem 1 needs three at every vertex.

## 9. Is a condition on rings necessary?

- For the proofs yes, by the lemma.
- For the statement some condition is needed: the complete graph with four vertices (ring 3) has -0.5; the cube graph (ring 4, 12 spins) has -0.453740 and a graph with 12 vertices and shortest ring four has -0.456231. The last two violate the bounds for g >= 6, the first one all of them. (Exact diagonalization in floating point, `checks/small_networks/`.)
- The bound for g = 6 is not violated by the networks with shortest ring five that we computed (all with 10 to 16 triangles, lowest -0.441647), so we do not know whether it already holds for g = 5.

## 10. Limits of the method

A bound that holds for all networks without rings shorter than g cannot exceed the energy of any such network. Energies in `checks/small_networks/RESULTS.md`: -0.441249 (24 spins, ring six), and upper bounds -0.43672 (36 spins, ring seven) and -0.43283 (45 spins, ring eight). For large g the limit is the energy of the infinite tree, about -0.4343 (numerical, arXiv:1308.3988 and arXiv:1510.08655). So the certificates are 0.010 to 0.016 below the known limits.

## 11. Related work

- Bounds from clusters: Anderson, Phys. Rev. 83, 1260 (1951); clusters with extra terms that cancel in the lattice sum: Kranitz and Penc, arXiv:2601.07800 (pyrochlore). On the kagome lattice: 29 sites with uniform couplings, -0.47519361, arXiv:2602.12998, Appendix D; clusters with rings and counterterms, -0.449032265, Left to Solve pull request 344906.
- Bounds that use the way the spins are coupled, for general spin: Baerwinkel, Schmidt and Schnack, arXiv:cond-mat/0210458 (sets of spins with homogeneous couplings).
- Keeping only a part of the information about distant spins in a chain of consistency conditions: Kull, Schuch, Dive, Navascues, arXiv:2212.03014 (one-dimensional chains; higher dimensions are named as an extension). The labels used here are the special case in which the reduction is a measurement of commuting pair spins. This makes the reduced problem a statement about 13 spins, and it is the closest method we know.
- All cubic graphs, classical models: Davies, Jenssen, Perkins, Roberts, arXiv:1610.08496 (Potts antiferromagnet, internal energy); with given shortest ring: Perarnau and Perkins, arXiv:1611.01474 (independent sets). Both use constraints on local neighbourhoods.
- Quantum models on general graphs: approximation algorithms for the largest energy of the Heisenberg model (King, arXiv:2209.02589, graphs without triangles) and conjectured bounds, proved for bipartite graphs (Apte, Parekh, Sud, arXiv:2506.03441). Networks of corner-sharing triangles contain triangles of spins, so neither applies directly.
- We found no earlier bound for a quantum spin model on all networks of corner-sharing triangles with given shortest ring. The search was short (24 December 2026), so this is weak evidence.
