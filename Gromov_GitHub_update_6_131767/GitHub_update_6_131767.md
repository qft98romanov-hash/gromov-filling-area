# Improve the certified filling-area bound to 6.131767130881802

The repository previously reported the orientable filling-area bound
`6.100893406052256…`. This update adds a stronger certificate based on
Robin Elliott's published 96-pair table and 96 additional midpoint pairs.

For a compact connected Riemannian surface with one boundary component
isometrically filling the circle of length $`2\pi`$, the new bound is

```math
\operatorname{Area}(M)
\ge \frac{160766328219326258341}{258767175379058688000}\,\pi^2
=6.13176713088180209050\ldots .
```

It holds without an orientability assumption. The proof requires the full
192-pair refined grid. Relative to Elliott's
$`(2395288871/3855931392)\pi^2=6.130958043535117\ldots`$, the exact gain is

```math
\frac{21213134673714341}{258767175379058688000}\,\pi^2
=0.00080908734668491375405\ldots .
```

## Changes

- Update the English and Russian READMEs with the new result, assumptions,
  exact comparison, verification instructions, and historical context.
- Add `updates/2026-12-01/` with the mathematical note, rational certificates,
  exact checkers, source-table data, replay provenance, and logs.
- Make `python verify.py` check the current certificate. Preserve the earlier
  verifier under `python verify.py --legacy`.
- Pin line endings for the new certificate package so GitHub Desktop/Windows
  checkouts preserve byte-exact certificate and transcript hashes.
- Refresh the repository and update-package checksum manifests.

## Validation

Executed successfully from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 python verify.py --extended --workers 2
```

The run checked all 6,784 leaves of the new phase tree, its 969 splits,
exact budgets and final rational increment; all 884,736 source-table entries;
the boundary-flux checks; and the additional independent arithmetic checks.
It returned the exact coefficient shown above.

The original Elliott dependency chain was separately replayed through
117,538,755 profile obligations. That completed replay is recorded in
`source_replay/`; the quick command checks its packaged records and hashes
rather than repeating the original full enumeration.

The legacy verifier's mathematical body is unchanged. Relative documentation
links and math-block structure were checked, and the patch was applied to a
clean checkout of the target base commit.

## Scope and attribution

The base table and signed-coarea framework are due to Robin Elliott,
[*Signed coarea bounds for Gromov's filling area conjecture*, v1](https://hexagonmath.org/pdf/2611.01488v1).
The upstream source is pinned to
[`7125c395d135aa86b8dd447774d25e5e0c7c681e`](https://github.com/robinarelliott/gromov-filling-area-lean/tree/7125c395d135aa86b8dd447774d25e5e0c7c681e).
The midpoint phase certificate and exact-budget refinement are documented in
this update.

The general bound $`2\pi`$ remains unproved. The new theorem has not been
formalized in Lean, and this update does not claim optimality of the construction.
