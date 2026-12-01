# Gromov's circle filling area conjecture

[Русская версия](README.ru.md)

**1 December 2026 — certified improvement.** For every compact, connected Riemannian surface with one boundary component that isometrically fills the circle of length $`2\pi`$, with no restriction on genus or orientability,

```math
\begin{aligned}
\mathrm{Area}(M)&\ge K,\\
K&=\frac{160766328219326258341}{258767175379058688000}\,\pi^2\\
 &=6.13176713088180209050\ldots .
\end{aligned}
```

This improves Robin Elliott's published bound $`C_{96}=6.13095804353511717675\ldots`$ by the exact positive amount

```math
K-C_{96}
=\frac{21213134673714341}{258767175379058688000}\,\pi^2
=0.00080908734668491375405\ldots .
```

The construction extends Elliott's fixed 96-pair table by 96 midpoint pairs. The proof needs all **192 protected antipodal pairs**; the original 96 constraints alone are not sufficient for the new assertion. The final checks use integer and rational arithmetic. The general conjecture $`\mathrm{Area}(M)\ge2\pi`$ remains open, and the new theorem is **not formalized in Lean**.

[Update and proof outline](updates/2026-12-01/README.md) · [Full mathematical note (PDF, Russian)](updates/2026-12-01/report/audit_RU.pdf) · [Exact certificate results](updates/2026-12-01/verification_summary.json) · [Verification log](updates/2026-12-01/verification_run.log) · [Elliott, version 1](https://hexagonmath.org/pdf/2611.01488v1).

### Earlier project results

The previous result, dated 30 November 2026, was $`K_{\mathrm{old}}=(346163855059091/560000000000000)\pi^2=6.10089340605225602256\ldots`$ for orientable fillings. It improved Qiyue Tang's Theorem 1.1 under the same hypotheses. Its first certificate gave $`6.10089340271818028\ldots`$, and an exact boundary refinement added $`(1081/3200000000000)\pi^2`$. These earlier certificates remain available in [proof/](proof/README.md) and [refinement/](refinement/README.md), and can be replayed with `python verify.py --legacy`.

## 1. The conjecture

Let $`C_L = \mathbb{R}/L\mathbb{Z}`$ be the circle of length $`L`$ with its shorter-arc distance. Let $`M`$ be a compact, connected, orientable Riemannian surface with one boundary component and an arclength parametrization $`\gamma \colon C_L \to \partial M`$. We say that $`M`$ is an isometric filling if

```math
d_M\bigl(\gamma(s),\gamma(t)\bigr)
= d_{C_L}(s,t)
= \min_{k\in\mathbb{Z}}\lvert s-t+kL\rvert
\qquad (s,t\in C_L).
```

Here $`d_M`$ is the intrinsic distance on all of $`M`$. So a path through the interior cannot shorten the distance between boundary points. For example, the flat unit disk has a chord of length $`2`$ between opposite boundary points, whereas the shorter boundary arc has length $`\pi`$.

Gromov conjectured that the infimum over all such fillings is

```math
\mathrm{FillArea}^{\mathrm{or}}(C_L)
= \inf_M \mathrm{Area}(M)
= \frac{L^2}{2\pi}.
```

The round hemisphere of radius $`L/(2\pi)`$ attains this area and preserves all equatorial distances. At $`L=2\pi`$, the conjectural lower bound is $`2\pi = 6.2831853071\ldots`$. Our result scales to $`\mathrm{Area}(M) \ge K (L/(2\pi))^2`$. [Gromov, *Filling Riemannian manifolds* (1983), § 2.2, p. 13](https://www.ihes.fr/~gromov/wp/site/wp-content/uploads/2018/08/fillingRiemannianManifolds.pdf#page=13).

## 2. Known cases and earlier bounds

The table uses $`L=2\pi`$ and writes $`A=\mathrm{Area}(M)`$.

| Hypotheses | Result | Source |
| --- | --- | --- |
| Genus zero (disk) | $`A\ge 2\pi`$. Identifying antipodal boundary points yields a real projective plane, to which Pu's systolic inequality applies. | [Pu, 1952](https://msp.org/pjm/1952/2-1/pjm-v2-n1-p06-s.pdf) · [Gromov, p. 59](https://www.ihes.fr/~gromov/wp/site/wp-content/uploads/2018/08/fillingRiemannianManifolds.pdf#page=59) |
| Genus one, and the hyperelliptic case in higher genus | $`A\ge 2\pi`$. In higher genus, the hypothesis concerns the orientation double cover of the closed surface obtained by identifying antipodal boundary points. | [Bangert, Croke, Ivanov and Katz, 2005, Theorem 1.7 and Corollary 1.8](https://arxiv.org/abs/math/0405583) |
| Arbitrary genus and orientability | $`A\ge 14\zeta(3)/\pi \approx 5.35677`$. A cubic perturbation gives $`A\gt 5.40154`$ for orientable fillings. | [Chen, Li and Zhong, 2026](https://arxiv.org/abs/2609.08251) |
| Arbitrary genus and orientability | $`A\ge 11\pi^2/20\approx 5.42828`$ via polyhedral fillings. | [Züst, 2026, Corollary 4.6](https://arxiv.org/html/2610.29593v1#S4.SS6) |
| Orientable, arbitrary genus | $`A\gt 6.06571278970403721852`$. Equation (1.3) gives the exact coefficient of $`\pi^2`$. | [Tang, 2026, Theorem 1.1](https://hexagonmath.org/pdf/2611.00218v2) |
| Arbitrary genus and orientability | $`A\ge (2395288871/3855931392)\pi^2=6.130958043535117\ldots`$. | [Elliott, 30 November 2026](https://hexagonmath.org/pdf/2611.01488v1) |
| Arbitrary genus and orientability | $`A\ge K=6.131767130881802\ldots`$. | [This update, 1 December 2026](updates/2026-12-01/README.md) |

Ivanov also proved filling minimality among disks for Riemannian disks whose geodesics are all minimizing. [Ivanov, *Filling minimality of Finslerian 2-discs*](https://arxiv.org/abs/0910.2257).

## 3. Proof and optimization

### Current certificate: 96 original pairs and 96 midpoints

The current construction starts from Elliott's 96-pair table at pinned commit [`7125c395d135aa86b8dd447774d25e5e0c7c681e`](https://github.com/robinarelliott/gromov-filling-area-lean/tree/7125c395d135aa86b8dd447774d25e5e0c7c681e). Midpoint tent functions have pairwise disjoint active supports. On each support, the old table reduces to one fixed local block; a rational 96-entry column extends it to a $`97\times97`$ disk-norm problem.

A complete phase tree has **969 branching nodes, 6,784 leaves, and maximum depth 10**. Its exact residual budget permits a further rational star-matrix increment. The final boundary action is $`K`$. The signed-coarea argument applies without an orientability assumption. [Detailed proof outline](updates/2026-12-01/README.md#construction-and-proof-outline) · [Final rational column](updates/2026-12-01/enhancement/refined_certificate.json).

The original source dependency chain was separately replayed through **117,538,755 profile obligations**. The current quick verification replays the new certificate and checks source-table identity and the saved provenance records; it does not repeat that full source replay. [Full source replay instructions and records](updates/2026-12-01/source_replay/README_SOURCE_RU.txt).

### Earlier 14/28/56-pair construction: 30 November 2026

The following construction explains $`K_{\mathrm{old}}`$ and is retained as part of the project's research history.


#### Distance coordinates

Set $`L=2\pi`$, $`h=\pi/n`$, and $`\alpha_i=ih`$. Each antipodal pair defines a 1-Lipschitz distance coordinate.

```math
F_i(x)=\frac{d_M(x,\gamma(\alpha_i+\pi))-d_M(x,\gamma(\alpha_i))}{2},
\qquad X_i=F_i/h.
```

On the boundary $`F_i(\gamma(s))=\pi/2-d_{C_{2\pi}}(s,\alpha_i)`$. For $`i\lt j`$ and $`k=j-i`$, the pair $`(X_i,X_j)`$ takes values in the rectangle $`R_{n,k}`$ given by $`\lvert u-v\rvert\le k`$ and $`\lvert u+v\rvert\le n-k`$. Its boundary trace traverses the perimeter of $`R_{n,k}`$ once.

#### Boundary integral and comass

We use the 2-form

```math
\Omega = \sum_{i\lt j} f_{ij}(X_i,X_j)\,dF_i\wedge dF_j,
```

with weights that are constant on rectangular cells. For the indicator of a rectangle $`I\times J`$, the summand is $`h^2\,dP_I(X_i)\wedge dP_J(X_j)`$, where $`P_I'`$ and $`P_J'`$ are the respective indicator functions almost everywhere. Stokes' theorem and Green's formula give the integral $`h^2\,\lvert R_{n,k}\cap(I\times J)\rvert`$, where the bars denote area. The boundary data therefore fix the integral on every admissible filling. When the form has comass at most one, this integral gives a lower bound for the Riemannian area. The distance coordinates, boundary integral and inheritance rules follow Tang's method. [Tang, §§ 2–5](https://hexagonmath.org/pdf/2611.00218v2) · [Proof details](proof/math_RU.md).

In a given cell, let $`W`$ be the skew-symmetric matrix of weights. In an orthonormal frame, the derivatives of each $`F_i`$ give a vector $`w_i=(a_i,b_i)`$ in the unit disk. A real diagonal matrix $`D`$ with $`2D+iW\succeq0`$ and $`\mathrm{tr}(D)\le1`$ certifies that

```math
\left\lvert \sum_{i\lt j} W_{ij}\det(w_i,w_j)\right\rvert\le1 .
```

This follows by testing the Hermitian inequality on $`z=a+ib`$ and its complex conjugate. We optimized 747 free weights jointly. When a grid is doubled, the interior coefficients are inherited and the weights near the ends of the coordinate range are optimized again.

| Antipodal pairs | Matrices verified | Boundary integral divided by $`\pi^2`$ |
| ---: | ---: | ---: |
| 14 | 125,788 | $`238641967436387/400000000000000`$ |
| 28 | 29,640 | $`67664268715249/112000000000000`$ |
| 56 | 14,590 | $`49445171950693/80000000000000`$ |

#### Boundary correction

The base form gives $`6.100053583714\ldots`$. We add a midpoint $`v`$ to each arc between consecutive anchors and set $`H_v=(F_v-\pi/2+h/2)_+`$. The sets where $`H_v`$ is positive are pairwise disjoint. On each such set we add a rotated copy of $`dH_v\wedge\sum_i c_i\,dF_i`$. The 56 new coefficients yield an enlarged matrix. To certify its comass we cover the space of relative phases of unit vectors by a tree with 344 leaves. For the refined vector, $`\sum_i c_i-2c_0=595642553/62500000000`$. Its contribution is $`\pi^2(\sum_i c_i-2c_0)/112`$. Adding it to the base value gives $`K_{\mathrm{old}}`$. [Phase proof](proof/phases_RU.md) · [First boundary certificate](proof/boundary.json) · [Refined certificate](refinement/boundary.json) · [Optimization history](algorithm/SEARCH_RU.md).

## 4. Limits of the construction

For the **earlier 14/28/56-pair family**, with its chosen grids, inheritance rules and disk constraints, a dual certificate bounds the best boundary integral over all 803 coefficients by $`6.151468`$. Even after arbitrarily many further dyadic subdivisions of the boundary arcs, corrections of the form $`dH_v\wedge\sum_i c_{vi}\,dF_i`$ with coefficients constant on each arc and involving any earlier coordinate satisfy

```math
B\le \frac{2500374996914374584623}{4000000000000000000000}\,\pi^2
=6.169428018479975\ldots .
```

Here $`B`$ is the boundary integral of a disk-normalized form in that earlier family. This ceiling is not a bound on the new Elliott-based construction. The current oriented filling-area infimum lies between $`K`$ and $`2\pi`$. [Dual bounds](proof/dual_RU.md) · [Bounds for all dyadic depths](proof/dyadic_RU.md).

For the new **fixed 96-pair base and one layer of constant midpoint columns**, a separate exact dual certificate bounds the best signed boundary action by $`6.132875721321471`$. The corresponding absolute coarea ceiling is $`6.157618977222798`$. These are upper bounds on particular certificate families, not upper bounds on filling area; attainability is not claimed. [Scope and certificates](updates/2026-12-01/limit/README_RU.txt).

**The goal is to complete the proof for arbitrary genus, with $`6.2`$ as the next milestone.** One extension uses exact 2-forms whose coefficients depend on three coordinates. These can change the interior comass while preserving the boundary integral. A uniform $`6.2`$ bound remains open in this extended family. [Three-coordinate correction](proof/three_coordinates_RU.md).

## 5. Reproducing the computations

### Current bound

The tested setup uses Python 3.12, NumPy 2.3.5, mpmath 1.3.0, and a GCC-compatible C++17 compiler with OpenMP and `__int128` on Linux or WSL. From the repository root:

```sh
python -m pip install -r updates/2026-12-01/requirements.txt
OPENBLAS_NUM_THREADS=1 python verify.py --extended --workers 2
```

The default `python verify.py` checks the current certificate; `--extended` adds independent arithmetic checks. Without a C++ compiler, use `python verify.py --python --extended`. This changes the phase backend to arbitrary-precision Python integers; NumPy and, for `--extended`, mpmath are still required. Run without `python -O`.

Successful verification ends with:

```text
ALL REQUESTED NEW-CERTIFICATE CHECKS PASSED
Area coefficient: 160766328219326258341/258767175379058688000
```

The command checks the new phase tree, final rational increment, boundary flux, all 884,736 entries of the base table, and saved source-replay hashes. The full original source replay is a separate, larger check documented in [source_replay/](updates/2026-12-01/source_replay/README_SOURCE_RU.txt).

### Historical bound: 30 November 2026


The previous orientable bound remains independently reproducible from the repository root.

```sh
python verify.py --legacy
```

Python 3.10 or later with assertions enabled is sufficient. On Linux, compiling the optional C++17 checker speeds up the matrix tests.

```sh
c++ -std=c++17 -O3 -shared -fPIC proof/oriented/fastcheck.cpp -o proof/oriented/libfastcheck.so
python verify.py --legacy
```

The checker enumerates the cells, verifies the 170,018 base matrices, the boundary phase trees and the dual bounds, and reports the exact refined coefficient.

```text
Verified refined area coefficient: 346163855059091/560000000000000 times pi^2 (344 phase leaves).
```

An independent check of matrix positivity uses NumPy to propose Gram factors and integer arithmetic to verify the residuals. Both matrix checkers use the same profile cell description. The finest grid is enumerated a second way, and the boundary integral is recomputed directly along the circle. [Commands and logs](validation/README.md).

| Material | Location |
| --- | --- |
| Current 192-pair theorem, certificates, source replay, and exact checkers | [updates/2026-12-01/](updates/2026-12-01/README.md) |
| Proof notes, rational certificates and exact checkers | [proof/](proof/README.md) |
| Refined boundary weights and two independent matrix checks | [refinement/](refinement/README.md) |
| Numerical optimization and how the coefficients were obtained | [algorithm/](algorithm/SEARCH_RU.md) |
| Search scripts, intermediate arrays and logs | [computations/](computations/README.md) |

The computation index lists 2,899 preserved paths. Six archives, named `gromov-search-data-01.zip` through `gromov-search-data-06.zip`, contain the large intermediate arrays. The files tracked in this repository suffice for `python verify.py --legacy`. [Data inventory](computations/FILES.tsv) · [Restoring the search data](computations/README.md) · [Archive checksums](computations/RELEASE_SHA256SUMS).
