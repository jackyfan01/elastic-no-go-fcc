# Central-force elastic media cannot realize the f(R) coefficient lock — code and certificates

Replication code for the paper:

> **Central-Force Elastic Media Cannot Realize the f(R) Coefficient Lock: A Shell-Independent No-Go**

All certificates are exact rational/symbolic computations (Python + sympy; a few scripts also use numpy/scipy for root finding). No external data are needed.

## Requirements

- Python 3.11+
- `sympy`, `numpy`, `scipy`

```
pip install sympy numpy scipy
```

## What each script establishes

| Script | Claim | Expected final line |
|---|---|---|
| `scripts/check_green_operators_20261205.py` | Kelvin divergence `-(F·r)/(8π(λ+2μ)r³)` has no μ in the numerator (relative error ~1e-8); scalar source excites only the dilatation channel | `RESULT: PASS` |
| `scripts/check_lattice_continuum_20261205.py` | fcc central-force long-wave limit: Cauchy relation, transverse degeneracy, isotropy at k2/k1 = 1/4, Lorentz-violation coefficient | `RESULT: PASS` |
| `scripts/check_fcc_shells_n5_20261206.py` | correct fcc shells (d² = 2,4,6,8,10…) give a positive, Born-stable q⁴-covariant solution at n=4 | `RESULT: PASS` |
| `scripts/check_ratio95_robust_n6_20261206.py` | A_T/A_L = 1/5 across n = 4, 5, 6 covariance solutions (spread < 1e-6) | `RESULT: PASS` |
| `scripts/check_shell4_and_angular_20261206.py` | 4-shell covariance attempt; angular q⁴ coefficients (observation section) | `RESULT: PASS` |
| `scripts/check_microdilatation_20261205.py` | micro-dilatation share s = K/m²; 1/3 ⇔ κ = 1.25 k₁; q⁴ covariance check | `RESULT: PASS` |
| `scripts/check_linalg_identity_20261206.py` | tensor projection onto the O(3)-covariant basis; residual matrix rank 2 across 24 fcc shells (d² ≤ 50) | `RESULT: PASS` |
| `scripts/extract_lambda_certificate_20261206.py` | explicit certificate `B − 4A = −½ R[(0,0),x²y²]` with λ = (−1/2, 0), zero mismatch on 24 shells | `RESULT: PASS` |
| `scripts/check_shellfree_identity_20261206.py` | shell-independent polynomial identity for a generic orbit (a,b,c) over its 48 cubic images | `RESULT: PASS` |
| `scripts/derive_explicit_basis_20261207.py` | explicit two-generator residual basis G1, G2 and span check | `RESULT: PASS` |

## Reproduction

```
python scripts/check_shellfree_identity_20261206.py
python scripts/extract_lambda_certificate_20261206.py
python scripts/check_ratio95_robust_n6_20261206.py
```

The two-line algebra behind the theorem (paper Appendix B):

- `A = 2(S6 + 28 Σ + 36 Q) / (195 D)`
- `B = 2(2 S6 + 17 Σ + 72 Q) / (39 D)`
- `R_(00,x²y²) = −4(2 S6 − 9 Σ + 72 Q) / (65 D)`
- with `D = a²+b²+c²`, `S6 = a⁶+b⁶+c⁶`, `Σ = Σ_sym a⁴ b²`, `Q = a²b²c²`;
  hence `B − 4A = 2S/(65D)`, `½ R = −2S/(65D)`, `S = 2S6 − 9Σ + 72Q`.

## Scope and non-claims

- Central-force fcc lattices only; non-central (Cosserat/multipole) media are outside the theorem.
- The 1/3 no-go is a structural (source–propagator) argument, not a numerical fit.
- These certificates verify the algebra; they do not constitute an external peer review.

## Citation and archive

Concept DOI (stable, resolves to the latest archived version): [10.5281/zenodo.24912104](https://doi.org/10.5281/zenodo.24912104).

The archived snapshot v1.0.1 contains README, MANIFEST.sha256, CITATION.cff and all scripts.
