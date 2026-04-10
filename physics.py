"""
physics.py — Core FRET physics functions.

Implements the full Forster resonance energy transfer pipeline:
  - Gaussian spectral approximations
  - Spectral overlap integral J
  - Forster radius R0 computation
  - FRET efficiency E(r, R0)
  - Concentration-to-distance mapping
  - Fluorescence signal computation

All spectral quantities use the shared wavelength grid LAMBDA_NM.
"""
from __future__ import annotations

import numpy as np

from molecules import AcceptorMolecule, DonorMolecule

# NumPy 2.0 removed trapz; use trapezoid (available since 2.0) with fallback
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)

# Shared wavelength grid (300 to 900 nm, 1 nm steps)
LAMBDA_NM = np.arange(300.0, 901.0, 1.0)


# ---------------------------------------------------------------------------
# Spectral helpers
# ---------------------------------------------------------------------------

def gaussian_spectrum(
    peak_nm: float,
    fwhm_nm: float,
    wavelengths: np.ndarray = LAMBDA_NM,
) -> np.ndarray:
    """Gaussian approximation to an emission or absorption spectrum.

    Parameters
    ----------
    peak_nm:
        Peak wavelength (nm).
    fwhm_nm:
        Full-width at half-maximum (nm).
    wavelengths:
        Wavelength array to evaluate on (nm).

    Returns
    -------
    np.ndarray
        Unnormalised Gaussian lineshape, peak = 1.
    """
    sigma = fwhm_nm / 2.3548256  # FWHM -> sigma
    return np.exp(-0.5 * ((wavelengths - peak_nm) / sigma) ** 2)


def donor_emission_normalized(
    donor: DonorMolecule,
    wavelengths: np.ndarray = LAMBDA_NM,
) -> np.ndarray:
    """Donor emission spectrum normalised to unit area (nm^-1).

    Parameters
    ----------
    donor:
        DonorMolecule instance.
    wavelengths:
        Wavelength grid (nm).

    Returns
    -------
    np.ndarray
        Normalised donor emission, integral over wavelengths = 1.
    """
    spec = gaussian_spectrum(donor.emission_peak_nm, donor.emission_fwhm_nm, wavelengths)
    area = _trapz(spec, wavelengths)
    if area <= 0.0:
        return np.zeros_like(spec)
    return spec / area


def acceptor_absorption(
    acceptor: AcceptorMolecule,
    wavelengths: np.ndarray = LAMBDA_NM,
) -> np.ndarray:
    """Acceptor molar absorption coefficient spectrum (M^-1 cm^-1).

    Parameters
    ----------
    acceptor:
        AcceptorMolecule instance.
    wavelengths:
        Wavelength grid (nm).

    Returns
    -------
    np.ndarray
        Spectral molar absorption coefficient (M^-1 cm^-1).
    """
    spec = gaussian_spectrum(acceptor.absorption_peak_nm, acceptor.absorption_fwhm_nm, wavelengths)
    return spec * acceptor.extinction_coeff_M_inv_cm


# ---------------------------------------------------------------------------
# Spectral overlap integral
# ---------------------------------------------------------------------------

def spectral_overlap_integral(
    donor: DonorMolecule,
    acceptor: AcceptorMolecule,
    wavelengths: np.ndarray = LAMBDA_NM,
) -> float:
    """Compute the spectral overlap integral J.

    J = integral[ f_D(lambda) * epsilon_A(lambda) * lambda^4 d(lambda) ]

    Units: M^-1 cm^-1 nm^4
    f_D is normalised to unit area (nm^-1).
    epsilon_A is in M^-1 cm^-1.
    lambda is in nm.

    The Gaussian spectra naturally decay away from peak so integration over
    the full grid is both correct and physically clean.

    Parameters
    ----------
    donor, acceptor:
        Molecule instances.
    wavelengths:
        Shared wavelength grid (nm).

    Returns
    -------
    float
        J in M^-1 cm^-1 nm^4.
    """
    f_D = donor_emission_normalized(donor, wavelengths)
    eps_A = acceptor_absorption(acceptor, wavelengths)
    integrand = f_D * eps_A * wavelengths ** 4
    return float(_trapz(integrand, wavelengths))


# ---------------------------------------------------------------------------
# Forster radius
# ---------------------------------------------------------------------------

def forster_radius_from_overlap(
    donor: DonorMolecule,
    acceptor: AcceptorMolecule,
    kappa_sq: float = 0.667,
    J: float | None = None,
) -> float:
    """Compute the Forster radius R0 from overlap integral and photophysics.

    R0^6 = 8.793e-11 * kappa^2 * Phi_D * J / n^4   [nm^6]
    R0   = (R0^6)^(1/6)                              [nm]

    The constant 8.793e-11 applies when:
        J  is in M^-1 cm^-1 nm^4
        n  is dimensionless
        R0 is returned in nm

    Parameters
    ----------
    donor, acceptor:
        Molecule instances.
    kappa_sq:
        Orientation factor (default 2/3 for random dynamic averaging).
    J:
        Pre-computed spectral overlap integral; computed fresh if None.

    Returns
    -------
    float
        R0 in nm (0.0 if calculation is non-physical).
    """
    if J is None:
        J = spectral_overlap_integral(donor, acceptor)
    n = donor.refractive_index_medium
    R0_6 = 8.793e-11 * kappa_sq * donor.quantum_yield * J / (n ** 4)
    if R0_6 <= 0.0:
        return 0.0
    return float(R0_6 ** (1.0 / 6.0))


# ---------------------------------------------------------------------------
# FRET efficiency
# ---------------------------------------------------------------------------

def fret_efficiency(r: np.ndarray, R0: float) -> np.ndarray:
    """Compute FRET efficiency for an array of distances.

    E = 1 / (1 + (r / R0)^6)

    Parameters
    ----------
    r:
        Donor-acceptor distance array (nm).
    R0:
        Forster radius (nm).

    Returns
    -------
    np.ndarray
        FRET efficiency values in [0, 1].
    """
    r = np.asarray(r, dtype=float)
    if R0 <= 0.0:
        return np.zeros_like(r)
    return 1.0 / (1.0 + (r / R0) ** 6)


# ---------------------------------------------------------------------------
# Concentration-to-distance mapping
# ---------------------------------------------------------------------------

def concentration_to_distance(
    concentration: np.ndarray,
    r_min: float,
    r_max: float,
    Kd: float,
    use_sigmoid: bool = False,
    hill_n: float = 1.5,
    ec50: float = 8.0,
) -> np.ndarray:
    """Map Nef concentration to donor-acceptor distance.

    Two modes are supported:

    Langmuir (default, use_sigmoid=False):
        r(C) = r_min + (r_max - r_min) / (1 + C/Kd)

    Hill sigmoid (use_sigmoid=True):
        fraction_bound = C^n / (EC50^n + C^n)
        r(C) = r_max - (r_max - r_min) * fraction_bound

    Both produce r_max at C=0 and approach r_min at high C.

    Parameters
    ----------
    concentration:
        Array of Nef concentrations (nM).
    r_min, r_max:
        Distance bounds (nm).
    Kd:
        Dissociation constant (nM) for Langmuir mode.
    use_sigmoid:
        Switch to Hill mode.
    hill_n:
        Hill coefficient.
    ec50:
        EC50 in Hill mode (nM).

    Returns
    -------
    np.ndarray
        Distances clipped to [r_min, r_max] (nm).
    """
    c = np.maximum(np.asarray(concentration, dtype=float), 0.0)
    if use_sigmoid:
        cn = c ** hill_n
        ec50n = ec50 ** hill_n
        frac = cn / (ec50n + cn + 1e-12)
        r = r_max - (r_max - r_min) * frac
    else:
        r = r_min + (r_max - r_min) / (1.0 + c / (Kd + 1e-12))
    return np.clip(r, r_min, r_max)


# ---------------------------------------------------------------------------
# Fluorescence signals
# ---------------------------------------------------------------------------

def fluorescence_signals(
    E: np.ndarray,
    I_donor_max: float,
    I_acceptor_max: float,
    direct_excitation_fraction: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute donor and acceptor fluorescence intensities from FRET efficiency.

    I_D = I_donor_max * (1 - E)
    I_A = I_acceptor_max * E + direct_excitation_fraction * I_acceptor_max

    Parameters
    ----------
    E:
        FRET efficiency array (dimensionless, 0-1).
    I_donor_max:
        Donor intensity at zero FRET (AU).
    I_acceptor_max:
        Acceptor intensity at 100% FRET (AU).
    direct_excitation_fraction:
        Fraction of acceptor directly excited by donor excitation.

    Returns
    -------
    I_D, I_A : np.ndarray
        Donor and acceptor intensities (AU).
    """
    E = np.asarray(E, dtype=float)
    I_D = I_donor_max * (1.0 - E)
    I_A = I_acceptor_max * E + direct_excitation_fraction * I_acceptor_max
    return I_D, I_A
