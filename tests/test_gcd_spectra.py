import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from verify_gcd_spectra import (
    verify_theorem_2_cholesky_and_quartet,
    verify_theorem_3_all_alpha_asymptotics,
    verify_theorem_4_and_5_spectrum_and_moments,
)


def test_theorem_2_cholesky_rkhs_and_quartet():
    r = verify_theorem_2_cholesky_and_quartet()
    assert r["max_inv_entry_err"] < 1e-10
    assert r["max_dirichlet_char_err"] < 1e-11
    assert r["max_invariance_err"] < 1e-12


def test_theorem_3_all_alpha_linear_asymptotics():
    r = verify_theorem_3_all_alpha_asymptotics()
    assert len(r["asymptotic_benchmarks"]) == 4


def test_theorems_4_and_5_kms_spectrum_and_frobenius_trichotomy():
    r = verify_theorem_4_and_5_spectrum_and_moments()
    assert r["primorial_max_err"] < 1e-13
    assert r["max_tr2_finite_err"] < 1e-11
