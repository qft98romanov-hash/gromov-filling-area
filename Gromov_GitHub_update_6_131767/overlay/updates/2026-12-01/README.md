# Certified midpoint improvement of Elliott's filling-area bound

**Research update — 1 December 2026.**

This update gives an exact, computer-assisted lower bound for the area of an isometric filling of a circle. It combines Elliott's published 96-pair table with 96 additional midpoint pairs and a complete finite certificate for the new local inequality.

```math
\boxed{\operatorname{Area}(M)\ge B
=\frac{160766328219326258341}{258767175379058688000}\,\pi^2
=6.13176713088180209050\ldots.}
```

The theorem applies to both orientable and nonorientable surfaces. The target $`2\pi=6.283185307179586\ldots`$ remains unproved for general orientable fillings. The new theorem has not been formalized in Lean.

## Theorem and normalization

Let $`M`$ be a compact connected Riemannian surface with one boundary component, parametrized by arclength as $`\gamma:\mathbb R/(2\pi\mathbb Z)\to\partial M`$. Assume that the boundary is an isometric copy of the circle:

```math
d_M(\gamma(s),\gamma(t))
=\min_{k\in\mathbb Z}|s-t+2\pi k|.
```

Then $`\operatorname{Area}(M)\ge B`$, without an orientability assumption.

In fact, the proof only needs the 192 protected antipodal pairs in the uniform refined grid:

```math
d_M\!\left(\gamma\!\left(\frac{j\pi}{192}\right),
\gamma\!\left(\frac{j\pi}{192}+\pi\right)\right)=\pi,
\qquad 0\le j<192.
```

These are 96 original pairs and 96 midpoint pairs. The improved bound is not asserted under only the original 96 distance constraints. For a boundary circle of length $`L`$, scaling gives

```math
\operatorname{Area}(M)\ge B\left(\frac{L}{2\pi}\right)^2.
```

## Exact comparison

Elliott's bound in [*Signed coarea bounds for Gromov's filling area conjecture*, hexagon:2611.01488v1](https://hexagonmath.org/pdf/2611.01488v1) is

```math
C_{96}=\frac{2395288871}{3855931392}\,\pi^2
=6.13095804353511717675\ldots.
```

The exact improvement is

```math
B-C_{96}
=\frac{21213134673714341}{258767175379058688000}\,\pi^2
=0.00080908734668491375405\ldots>0.
```

The project's previous bound, dated 30 November 2026, was
$`\frac{346163855059091}{560000000000000}\pi^2=6.100893406052256\ldots`$.
The present construction starts from Elliott's stronger table; it is a new certified midpoint extension of that table.

Exact coefficients and rigorous decimal enclosures are recorded in [verification_summary.json](verification_summary.json). The full mathematical argument is in [the research note (PDF, Russian)](report/audit_RU.pdf), with [LaTeX source](report/audit_RU.tex).

## Construction and proof outline

Set $`n=96`$ and $`h=\pi/n`$. For a boundary point $`v`$, define the 1-Lipschitz antipodal coordinate

```math
F_v(x)=\frac{d_M(x,\gamma(v+\pi))-d_M(x,\gamma(v))}{2}.
```

Protected antipodal distances imply the exact boundary values
$`F_v(\gamma(s))=\pi/2-d_{S^1}(s,v)`$.

1. **Disjoint midpoint supports.** At $`v_k=(k+1/2)h`$, define
   $`T_k=(F_{v_k}-\pi/2+h/2)_+`$ for $`0\le k<2n`$.
   The inequality $`F_v+F_w\le\pi-d_{S^1}(v,w)`$ shows that at most one $`T_k`$ is positive at a point. The differentials vanish almost everywhere on the zero level sets.

2. **One local matrix.** Write $`f_i=F_{ih}`$ and extend by $`f_{i+n}=-f_i`$. On each active support the old coordinates lie in a fixed table cell, up to the checked cyclic and antipodal symmetries. Adding
   $`dT_k\wedge d(\sum_i c_i f_{k+i})`$ therefore reduces to the disk-norm bound for

   ```math
   B(c)=\begin{pmatrix}W&-c\\c^T&0\end{pmatrix},
   \qquad
   \beta(B(c))=\sup_{|w_i|\le1}
   \left|\sum_{i<j}B(c)_{ij}\det(w_i,w_j)\right|\le1,
   ```

   where $`w_i\in\mathbb R^2`$. Outside the supports, Elliott's original global certificate applies.

3. **Complete phase certificate.** A rational column $`c^{\mathrm{ph}}`$ is certified by a tree with 969 branching nodes, 6,784 leaves, and maximum depth 10. Each split covers all relative phases using eight sectors; each leaf has an exactly checked conditional positive-semidefinite Hermitian matrix of size $`97\times97`$. The resulting norm budget is

   ```math
   \beta(B(c^{\mathrm{ph}}))\le
   b=\frac{1347736501871291659}{1347745705099264000}<1.
   ```

4. **Use the remaining budget exactly.** Put

   ```math
   \varepsilon=1-b=\frac{9203227972341}{1347745705099264000},
   \qquad
   c^*=c^{\mathrm{ph}}+(-\varepsilon/2,\varepsilon/2,0,\ldots,0).
   ```

   The disk norm of this star-shaped increment equals its column's $`\ell^1`$ norm, namely $`\varepsilon`$. Hence $`\beta(B(c^*))\le b+\varepsilon=1`$.

5. **Evaluate the boundary action.** Each midpoint contributes a triangular boundary tent of integral $`h^2/4`$. With

   ```math
   s(c^*)=\sum_i c_i^*-2c_0^*
   =\frac{21213134673714341}{1347745705099264000},
   ```

   the total gain is $`\pi^2s(c^*)/(2n)`$, giving exactly $`B-C_{96}`$ above.

For orientable fillings, the boundary evaluation uses Stokes' theorem. For arbitrary orientability, the reflection identity for row determinants, the area/coarea argument, and mod-two winding give the same lower bound. The final certificate also checks nonnegativity of every boundary row flux on the refined half-grid, so its absolute coarea action equals its signed boundary action.

## What has been checked

The proof combines an analytic geometric argument with finite integer and rational certificates. Numerical optimization was used to find candidates; floating-point solver output is not the final admissibility test.

| Verification layer | Recorded result |
| --- | --- |
| Elliott's original dependency chain | 117,538,755 profile obligations replayed, including the 24-, 48-, and 96-pair dependencies |
| Source-table identity | All 884,736 entries matched between the published representations and the working table |
| New local phase tree | All 6,784 leaves checked, together with tree coverage and rational budgets |
| Exact final increment | Parent certificate, remaining budget, disk-norm increment, and boundary action checked |
| Independent arithmetic checks | Rational Gram checks for the initial SDP; the first 16 final phase leaves also checked with Python arbitrary-precision integers |

The original count refers to certificate obligations across the dependency chain, not necessarily distinct matrices. The fast phase checker uses guarded signed 128-bit integer arithmetic and a conservative Schur test. The Python phase backend uses arbitrary-precision integers; the remaining checks still require NumPy.

**The command below rechecks the new certificates and the packaged provenance records. It does not rerun the 117-million-obligation source replay.** The completed source replay has its own [manifest](source_replay/replay_manifest.json), [instructions](source_replay/README_SOURCE_RU.txt), and logs. The external Lean project was not built in this run.

## Reproduce the new certificate

From the repository root, on Linux or WSL, with Python 3.12, NumPy, mpmath, and a GCC-compatible C++17 compiler supporting OpenMP and `__int128`:

```sh
python -m pip install -r updates/2026-12-01/requirements.txt
OPENBLAS_NUM_THREADS=1 python updates/2026-12-01/verify_all.py --extended --workers 2
```

Without a C++ compiler, use the slower arbitrary-precision Python phase checker. NumPy is still required for the other checks, and mpmath for `--extended`:

```sh
python updates/2026-12-01/verify_all.py --python --extended
```

Run without `python -O`: assertions are part of certificate verification. Successful verification ends with `ALL REQUESTED NEW-CERTIFICATE CHECKS PASSED` and the exact coefficient
`160766328219326258341/258767175379058688000`.

The decisive new files are [the phase tree](enhancement/phase_certificate_7_q.json), [the final column](enhancement/refined_certificate.json), [the phase checker](enhancement/certify_phase.py), and [the exact-budget checker](enhancement/refine_slack.py). The [verification summary](verification_summary.json) and [run log](verification_run.log) record the completed checks.

## Sources and attribution

- Robin Elliott, [*Signed coarea bounds for Gromov's filling area conjecture*, version 1](https://hexagonmath.org/pdf/2611.01488v1), 30 November 2026: the base 96-pair table, the original norm certificates, and the signed-coarea framework.
- Elliott's [source snapshot](https://github.com/robinarelliott/gromov-filling-area-lean/tree/7125c395d135aa86b8dd447774d25e5e0c7c681e), pinned to commit `7125c395d135aa86b8dd447774d25e5e0c7c681e`. Archive hashes and the complete replay provenance are in [source_replay/](source_replay/).
- The midpoint extension, phase certificate, exact-budget refinement, and their verification are the contributions documented in this update. Earlier project certificates remain available in [proof/](../../proof/) and [refinement/](../../refinement/).

This update establishes the displayed lower bound. It does not establish the conjectured value $`2\pi`$, an optimality claim for the construction, or a Lean formalization of the new theorem.
