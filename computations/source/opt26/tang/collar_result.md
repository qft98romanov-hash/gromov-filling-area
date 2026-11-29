# Quantitative strictness for a finite circle-filling calibration

Let M be a smooth isometric filling with one positively parameterized boundary of length L=2π. In a smooth inward normal collar of width r the metric is dt²+J(s,t)²ds². Put ℓ(t)=∫J(s,t)ds. Suppose that an alternating distance-coordinate calibration Ω with n anchors, boundary action S, has disc norm budget U for all profiles (including the actual zero-row interpretation on grid hyperplanes). Write A₀=S/U. For Tang's mixed 56-anchor calibration, A₀=ρ*π² provided his finite certificate holds.

Then the area of every smooth such surface satisfies
A ≥ A₀+ ∫₀ʳ [ℓ(t)−2√(2n ℓ(t)(ℓ(t)−L+4t))]₊ dt > A₀.

Proof. Write a_i=∂ₜF_i, b_i=J⁻¹∂ₛF_i, so a_i²+b_i²≤1 a.e. The signed boundary slope σ_i is 1 on one half of the boundary and −1 on the other. Each of the two distinguished endpoint values changes by at most t on its inward normal segment. Thus ∫σ_i ∂ₛF_i(s,t)ds≥L−4t. From a_i²≤1−b_i²≤2(1−σ_i b_i) we obtain ∫a_i²J ds≤2(ℓ(t)−L+4t) for almost every t. Put m=max_i |a_i|; for m>0 the vectors (a_i/m,b_i)/√2 belong to the unit disk, whence |aᵀWb|≤2mU, with the same conclusion if m=0. Also |aᵀWb|≤U using the original vectors. Cauchy–Schwarz gives ∫m Jds≤√(2n ℓ(t)(ℓ(t)−L+4t)). Use these two bounds on Ω in the collar and the original U outside. At t=0 the proposed nonnegative integrand tends to L by smoothness, so the improvement is strict for each M. No uniform positive numerical gap over arbitrary M follows from these bounds alone.

If the collar is an intrinsic product with width ≥L/(32n), integration gives Δ≥L²/(96n). For n=56 this is π²/1344≈0.00734345565557; conditional on Tang and this collar hypothesis, A>6.07305624535960. The same holds assuming ℓ(t)≤L throughout this width; the integrand before taking positive part is decreasing in ℓ wherever ℓ≥L−4t (for t≤L/4).
