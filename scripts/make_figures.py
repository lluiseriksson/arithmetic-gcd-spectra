#!/usr/bin/env python3
"""Generate publication-grade vector figures for Primary Track L (Arithmetic GCD-LCM Spectra)."""

from __future__ import annotations

import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np

from verify_gcd_spectra import build_K_alpha, sieve_primes

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

OUT_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_fig1_quartet_and_kms() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1), dpi=200)

    # Panel (a): All-alpha linear Euler-product constants C_tr(a), C_one(a), C_liou(a) on alpha in [0.4, 2.2]
    primes = sieve_primes(50000)
    alphas = np.linspace(0.42, 2.2, 120)
    c_tr, c_one, c_lio = [], [], []
    for a in alphas:
        et, eo, el = 1.0, 1.0, 1.0
        for p in primes:
            pa = p ** a
            et *= 1.0 + 2.0 / (p * (pa * pa - 1.0))
            eo *= 1.0 - 2.0 / (p * (pa + 1.0))
            el *= 1.0 + 2.0 / (p * (pa - 1.0))
        c_tr.append(et)
        c_one.append(eo)
        c_lio.append(el)

    ax1.plot(alphas, c_lio, "-", color="#c0392b", lw=2.0, label=r"Liouville $\lim \frac{1}{n}\lambda_n^\top K_\alpha^{-1}\lambda_n$")
    ax1.plot(alphas, c_tr, "-", color="#1b4f72", lw=2.0, label=r"Inverse trace $\lim \frac{1}{n}\mathrm{Tr}(K_\alpha^{-1})$")
    ax1.plot(alphas, c_one, "-", color="#196f3d", lw=2.0, label=r"Constant $\lim \frac{1}{n}\mathbf{1}_n^\top K_\alpha^{-1}\mathbf{1}_n$")
    ax1.axvline(0.5, color="#7f8c8d", ls=":", lw=1.2)
    ax1.axvline(1.0, color="#7f8c8d", ls="--", lw=1.2)
    ax1.text(0.52, 28.0, r"$\alpha = \frac{1}{2}$", fontsize=8.0, color="#555555")
    ax1.text(1.02, 28.0, r"$\alpha_c = 1$", fontsize=8.0, color="#555555")
    ax1.set_yscale("log")
    ax1.set_xlim(0.4, 2.22)
    ax1.set_ylim(0.18, 55.0)
    ax1.set_xlabel(r"Kernel exponent $\alpha$")
    ax1.set_ylabel(r"Asymptotic Euler-product constant (log scale)")
    ax1.set_title(r"(a) Exact All-$\alpha$ Linear Limits (Theorem 3.1)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax1.grid(True, ls=":", alpha=0.35)

    # Panel (b): Extreme eigenvalues lambda_min(K_alpha(n)) & lambda_max(K_alpha(n)) at n=300 vs exact KMS limits for alpha > 1
    alphas_e = np.linspace(0.25, 2.2, 40)
    lmins, lmaxs = [], []
    for a in alphas_e:
        K = build_K_alpha(240, float(a))
        eigs = np.linalg.eigvalsh(K)
        lmins.append(float(eigs[0]))
        lmaxs.append(float(eigs[-1]))

    a_kms = np.linspace(1.08, 2.2, 120)
    kms_max = [float((mp.zeta(a) ** 2) / mp.zeta(2.0 * a)) for a in a_kms]
    kms_min = [1.0 / v for v in kms_max]

    ax2.plot(a_kms, kms_max, "--", color="#c0392b", lw=1.6, label=r"KMS limit $\zeta(\alpha)^2/\zeta(2\alpha)$ ($\alpha > 1$)")
    ax2.plot(a_kms, kms_min, "--", color="#2e86c1", lw=1.6, label=r"KMS limit $\zeta(2\alpha)/\zeta(\alpha)^2$ ($\alpha > 1$)")
    ax2.plot(alphas_e, lmaxs, "o-", ms=3.5, color="#922b21", lw=1.3, label=r"Observed $\lambda_{\max}(K_\alpha(240))$")
    ax2.plot(alphas_e, lmins, "s-", ms=3.5, color="#1b4f72", lw=1.3, label=r"Observed $\lambda_{\min}(K_\alpha(240))$")
    ax2.axvline(1.0, color="#444444", ls="-.", lw=1.2)
    ax2.axvline(0.5, color="#888888", ls=":", lw=1.2)
    ax2.text(1.02, 0.008, r"$\alpha_c = 1$", fontsize=8.0, color="#333333")
    ax2.text(0.52, 0.008, r"$\alpha = \frac{1}{2}$", fontsize=8.0, color="#666666")
    ax2.set_yscale("log")
    ax2.set_xlim(0.22, 2.22)
    ax2.set_ylim(3e-3, 1.8e2)
    ax2.set_xlabel(r"Kernel exponent $\alpha$")
    ax2.set_ylabel(r"Extreme eigenvalues $\lambda_{\min}, \lambda_{\max}$ (log scale)")
    ax2.set_title(r"(b) Reciprocal KMS Spectrum & $\alpha_c = 1$ Transition")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)
    ax2.grid(True, ls=":", alpha=0.35)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig1_quartet_and_kms.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_quartet_and_kms.png", bbox_inches="tight", dpi=180)
    plt.close(fig)


def make_fig2_frobenius_staircase() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1), dpi=200)

    # Panel (a): Three-regime Frobenius transition Tr(K_alpha(n)^2)/n vs n across alpha in {0.15, 0.25, 0.40, 0.75}
    ns = [200, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000]
    max_n = max(ns)
    primes = sieve_primes(max_n)

    styles = [
        (0.15, "#c0392b", "o-", r"$\alpha = 0.15 < \frac{1}{4}$ ($\sim c_2 n^{0.40}$)"),
        (0.25, "#d68910", "s-", r"$\alpha = \frac{1}{4}$ ($\sim \frac{24}{\pi^2}\log n$)"),
        (0.40, "#196f3d", "^-", r"$\alpha = 0.40 > \frac{1}{4}$ (convergent)"),
        (0.75, "#2e86c1", "d-", r"$\alpha = 0.75 > \frac{1}{4}$ (convergent)"),
    ]
    for alpha, col, fmt, lbl in styles:
        pref = np.zeros(max_n + 1, dtype=np.float64)
        pref[1:] = np.cumsum(np.arange(1, max_n + 1, dtype=np.float64) ** (-2.0 * alpha))
        f_q = np.ones(max_n + 1, dtype=np.float64)
        for p in primes:
            f_q[p::p] *= 1.0 - p ** (-4.0 * alpha)
        vals = []
        for n in ns:
            qs = np.arange(1, n + 1)
            vals.append(float(np.sum(f_q[1 : n + 1] * (pref[n // qs] ** 2))) / n)
        ax1.plot(ns, vals, fmt, color=col, ms=4.5, lw=1.7, label=lbl)

    # Overlay exact power-law slope at alpha=0.15
    c2_015 = float(mp.zeta(1.4) / (mp.zeta(2.0) * (0.7 ** 2)))
    n_line = np.array([500.0, 100000.0])
    ax1.plot(n_line, c2_015 * (n_line ** 0.4), "--", color="#7b241c", lw=1.2, alpha=0.8,
             label=r"Exact $c_2(0.15)\, n^{0.4}$")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Matrix dimension $n$ (log scale)")
    ax1.set_ylabel(r"Normalized Frobenius moment $\frac{1}{n}\mathrm{Tr}(K_\alpha(n)^2)$")
    ax1.set_title(r"(a) Exact Three-Regime Transition at $\alpha_c(2) = \frac{1}{4}$")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)
    ax1.grid(True, ls=":", alpha=0.35)

    # Panel (b): Positive-moment threshold staircase alpha_c(k) = (k-1)/(2k) vs all-alpha analytic negative moments
    ks = np.arange(2, 17)
    a_crit = (ks - 1.0) / (2.0 * ks)
    ax2.step(ks, a_crit, where="mid", color="#c0392b", lw=2.0, label=r"Explosion threshold $\alpha_c(k) = \frac{k-1}{2k}$")
    ax2.scatter(ks, a_crit, s=36, color="#c0392b", edgecolor="black", lw=0.5, zorder=5)
    ax2.fill_between(ks, 0.0, a_crit, step="mid", color="#fadbd8", alpha=0.55,
                     label=r"Polynomial divergence $\frac{1}{n}\mathrm{Tr}(K_\alpha^k) \geq c\,n^{k(1-2\alpha)-1}$")
    ax2.axhline(0.5, color="#1b4f72", ls="--", lw=1.4, label=r"Accumulation line $\alpha = \frac{1}{2}$ ($\lambda_{\max}$)")
    ax2.annotate(r"$\alpha_c(2) = \frac{1}{4}$ (Frobenius)", xy=(2, 0.25), xytext=(4.2, 0.14),
                 arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0), fontsize=8.0)
    ax2.text(8.8, 0.04, r"Contrast: $\frac{1}{n}\mathrm{Tr}(K_\alpha^{-1})$ & $\frac{1}{n}\log\det K_\alpha$" + "\n" + r"remain finite for all $\alpha > 0$",
             fontsize=7.8, color="#196f3d", bbox=dict(boxstyle="round,pad=0.3", fc="#eafaf1", ec="#196f3d", lw=0.7))

    ax2.set_xlim(1.5, 16.5)
    ax2.set_ylim(0.0, 0.56)
    ax2.set_xlabel(r"Positive trace-moment order $k \geq 2$")
    ax2.set_ylabel(r"Critical kernel exponent $\alpha_c(k)$")
    ax2.set_title(r"(b) Moment-Explosion Staircase vs. All-$\alpha$ Negative Moments")
    ax2.legend(loc="center right", frameon=True, framealpha=0.92, fontsize=7.4)
    ax2.grid(True, ls=":", alpha=0.35)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig2_frobenius_staircase.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_frobenius_staircase.png", bbox_inches="tight", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_quartet_and_kms()
    make_fig2_frobenius_staircase()
    print("Generated Track L figures in", OUT_DIR)
