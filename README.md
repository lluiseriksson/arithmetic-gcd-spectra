# Spectral Phase Transitions of Normalized GCD-LCM Correlation Kernels

Verification code, figure generator, and manuscript source for:

**Lluis Eriksson** (*Independent Researcher, Östersund, Sweden*),
*Spectral Phase Transitions, Exact Hyperbolic-Trigonometric Inverse Laws, and Frobenius-Moment Thresholds of Normalized GCD-LCM Correlation Kernels* (2026).

## Reproducibility

```bash
python scripts/verify_gcd_spectra.py
pytest -q
python scripts/make_figures.py
```

## Key Verified Results
- **Theorem 2.1:** Exact Möbius–Jordan Cholesky inverse (`max err = 1.00e-12`), log-determinant (`rel err = 6.09e-16`), hyperbolic-trigonometric quartet (`<= 8.55e-11`), invariance `x_alpha^T K_alpha^-1 x_alpha = 1` (`3.66e-15`), and complex Dirichlet character mod 5 with ramified `chi(5) = 0` (`3.98e-12`).
- **Theorem 3.1:** All-$\alpha$ linear Euler-product limits verified at $n = 100{,}000$ across $\alpha \in \{0.5, 0.75, 1.0, 1.5\}$.
- **Theorems 4.1 & 5.1:** Reciprocal KMS spectrum for $\alpha > 1$, primorial $P_4 = 210$ Kronecker identity (`1.78e-15`), polynomial bounds at $\alpha = 0.25$, exact finite-$n$ Frobenius identity (`6.82e-13`), and $\alpha_c(2) = 1/4$ three-regime asymptotics at $n = 100{,}000$.
