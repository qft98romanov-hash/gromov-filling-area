# Unsigned Riemannian circle-filling certificate

For a compact Riemannian surface with one boundary component, of length 2π, whose boundary distances agree with the circle metric, the rational data in this archive give

    Area(M) ≥ (1439618345/2400000744) π² > 5.920191.

Orientability is unrestricted. From this folder run

    python -m pip install python-flint
    python verify.py n48.json

The verifier uses exact FLINT characteristic polynomials. It includes a slower rational LDL fallback if python-flint is unavailable. The JSON files are finite certificates. The optimizer is unnecessary for checking the result.

## Geometric normalization

Take 2n marked points separated by π/n on the boundary and put h=π/n. For i=0,...,n−1 define u_i=(d(·,a_i)−d(·,a_{i+n}))/(2h). Then −n/2≤u_i≤n/2 and u_{i+n}=−u_i. The covectors h du_i have norm at most 1. For j=i+k, the boundary of (u_i,u_j) traces the parallelogram |x−y|≤k and |x+y|≤n−k once. The image must cover its interior. Otherwise projection from a missing interior point gives a map to a circle whose boundary restriction has nonzero mod-2 degree. The boundary class maps to zero under inclusion in the surface over F₂. The area formula implies

    ∫_M p_ij(u_i,u_j) |h du_i ∧ h du_j| ≥ h² ∫_{parallelogram} p_ij(x,y) dx dy

for nonnegative piecewise constant p_ij. Grid coordinates in the files use units of 1/8. Coefficients at any pair-cell boundary can be set to zero. At an ambiguous point, any compatible simultaneous choice of neighbouring intervals dominating its nonnegative active weights suffices. For instance one may approximate the profile by a generic interior profile and use a finite subsequence of constant cell labels. Positive weights for cell interiors persist.

## Pointwise bound

At each compatible n-tuple of open intervals let the normalized pair weights be p_e/T. The integer t_e>0 and diagonals d_i in the files give a positive-definite matrix with diagonal d and off-diagonal t. Set l_e=ceil(p_e²/(4t_e)). The checker verifies

    Σ_i d_i + 2Σ_e t_e + 4Σ_e l_e ≤ 4T.

For covectors of norm at most one write the polar angles θ_i, choosing any angle for zero covectors. The triangle weights are nonnegative. Hence

    Σ_{i<j} p_ij |det(v_i,v_j)| ≤ Σ_{i<j} p_ij |sin(θ_i−θ_j)|.
    p_ij |sin(θ_i−θ_j)| ≤ l_ij + t_ij sin²(θ_i−θ_j).

A nonnegative quadratic form on the complex vector (exp(2iθ_j)) gives −2Σ t_ij cos(2θ_i−2θ_j) ≤ Σ d_i, proving that the total is at most T. Integrating yields the bound. Pair orbit reduction uses cyclic shifts, reflected boundary order, and the antipodal sign relation. The full verifier implements the group directly.

## Dyadic inheritance

At n=24 and n=48, outside the endpoint bands all odd gaps have weight zero. Within each parity class the remaining weights are bounded by one half of those from the preceding dyadic level at the rescaled parent coordinates u_i/2. Both parity subprofiles are admissible and together contribute at most one to the normalized norm. In configurations with any endpoint-band coordinate the verifier checks all compatible boxes with either endpoint band in the first coordinate, sufficient by cyclic symmetry. For these profiles the norm bound uses the local integer matrices instead of inheritance.
