"""
pair_registry.py — Registry of QD-FRET donor/acceptor pairs with computed physics.

Loads pre-defined pairs from pairs.json, auto-generates additional valid
pairs from the full molecule library, computes spectral overlap J and R0
for every pair, scores physicochemical compatibility, and returns a sorted
list of PairRecord objects ready for simulation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from molecules import AcceptorMolecule, DonorMolecule, load_molecules
from physics import (
    forster_radius_from_overlap,
    spectral_overlap_integral,
)


# ---------------------------------------------------------------------------
# PairRecord dataclass
# ---------------------------------------------------------------------------

@dataclass
class PairRecord:
    """Everything needed to simulate and evaluate one QD-FRET pair."""

    pair_id: str
    donor: DonorMolecule
    acceptor: AcceptorMolecule
    kappa_squared: float = 0.667
    r_min_nm: float = 3.5
    r_max_nm: float = 9.5
    Kd_base_nM: float = 5.0

    # Computed fields — populated by compute_physics()
    J: float = 0.0
    R0_computed_nm: float = 0.0
    R0_literature_nm: float | None = None
    R0_effective_nm: float = 0.0   # literature if available, else computed
    compatibility_score: float = 0.0
    spectral_separation_nm: float = 0.0   # acceptor abs peak - donor em peak
    is_valid: bool = True   # False if pair is spectroscopically unfeasible
    notes: str = ""

    def compute_physics(self) -> None:
        """Compute J, R0 and validate the pair in-place."""
        self.spectral_separation_nm = (
            self.acceptor.absorption_peak_nm - self.donor.emission_peak_nm
        )
        # Allow up to -20 nm overlap (donor emits slightly past acceptor abs peak)
        self.is_valid = self.spectral_separation_nm > -20.0

        self.J = spectral_overlap_integral(self.donor, self.acceptor)
        self.R0_computed_nm = forster_radius_from_overlap(
            self.donor, self.acceptor, self.kappa_squared, self.J
        )
        self.R0_effective_nm = (
            self.R0_literature_nm
            if self.R0_literature_nm is not None
            else self.R0_computed_nm
        )

    def I_donor_max(self, ref_I: float = 1000.0, ref_QY: float = 0.65) -> float:
        """Scale donor max intensity by quantum yield relative to reference."""
        return ref_I * self.donor.quantum_yield / ref_QY

    def I_acceptor_max(self, ref_I: float = 850.0, ref_eps: float = 250_000.0) -> float:
        """Scale acceptor max intensity by extinction coefficient."""
        return ref_I * self.acceptor.extinction_coeff_M_inv_cm / ref_eps


# ---------------------------------------------------------------------------
# Compatibility scoring
# ---------------------------------------------------------------------------

def _compute_compatibility(pair: PairRecord) -> float:
    """Compute a normalised compatibility score in [0, 1] for a PairRecord.

    The score is a weighted combination of:
      - Spectral overlap (tanh of J / J_ref)
      - R0 magnitude (capped at 10 nm)
      - Photostability of donor and acceptor
      - Donor blinking on-fraction
      - Spectral separation (sigmoid centred at 10 nm)
      - Donor stability in aqueous buffer
    """
    J_ref = 5e14  # M^-1 cm^-1 nm^4 reference for typical good pair
    J = pair.J
    R0 = pair.R0_effective_nm
    sep = pair.spectral_separation_nm

    score_spectral = float(np.tanh(J / J_ref))
    score_R0 = min(R0 / 10.0, 1.0)
    score_photostability = (
        (pair.acceptor.photostability_rank / 5.0)
        * (1.0 - pair.donor.photodegradation_rate_per_s / 0.015)
    )
    score_blinking = pair.donor.blinking_on_fraction
    score_separation = 1.0 / (1.0 + np.exp(-0.1 * (sep - 10.0)))
    score_stability = pair.donor.stability_in_buffer

    compatibility = (
        0.30 * score_spectral
        + 0.20 * score_R0
        + 0.15 * score_photostability
        + 0.10 * score_blinking
        + 0.15 * score_separation
        + 0.10 * score_stability
    )
    return float(np.clip(compatibility, 0.0, 1.0))


# ---------------------------------------------------------------------------
# PairRegistry
# ---------------------------------------------------------------------------

class PairRegistry:
    """Load, generate, compute, score, and rank all QD-FRET pairs.

    Parameters
    ----------
    molecules_json:
        Path to molecules.json.
    pairs_json:
        Path to pairs.json (predefined pairs with literature R0).
    """

    def __init__(self, molecules_json: Path, pairs_json: Path) -> None:
        self.molecules_json = Path(molecules_json)
        self.pairs_json = Path(pairs_json)

        # Load molecules
        self.donors, self.acceptors = load_molecules(self.molecules_json)

        # Load predefined pairs
        self._predefined: dict[str, dict] = {}
        self._load_predefined_pairs()

        # Build and score all pairs
        self.pairs: list[PairRecord] = []
        self._build_all_pairs()
        self._sort_by_compatibility()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_predefined_pairs(self) -> None:
        """Read pairs.json into a dict keyed by pair_id."""
        with open(self.pairs_json, "r") as fh:
            raw: list[dict] = json.load(fh)
        for entry in raw:
            self._predefined[entry["pair_id"]] = entry

    def _make_pair_id(self, donor_id: str, acceptor_id: str) -> str:
        return f"{donor_id}__{acceptor_id}"

    def _build_pair(
        self,
        donor: DonorMolecule,
        acceptor: AcceptorMolecule,
        literature_R0: float | None = None,
        kappa_squared: float = 0.667,
        r_min_nm: float = 3.5,
        r_max_nm: float = 9.5,
        Kd_base_nM: float = 5.0,
        notes: str = "",
    ) -> PairRecord:
        pid = self._make_pair_id(donor.id, acceptor.id)
        pair = PairRecord(
            pair_id=pid,
            donor=donor,
            acceptor=acceptor,
            kappa_squared=kappa_squared,
            r_min_nm=r_min_nm,
            r_max_nm=r_max_nm,
            Kd_base_nM=Kd_base_nM,
            R0_literature_nm=literature_R0,
            notes=notes,
        )
        pair.compute_physics()
        pair.compatibility_score = _compute_compatibility(pair)
        return pair

    def _build_all_pairs(self) -> None:
        """Construct PairRecord for every predefined pair, then auto-generate."""
        seen: set[str] = set()

        # 1. Predefined pairs (authoritative — have literature R0)
        for entry in self._predefined.values():
            donor_id = entry["donor_id"]
            acceptor_id = entry["acceptor_id"]
            if donor_id not in self.donors:
                print(f"[PairRegistry] Warning: donor '{donor_id}' not in molecules.json — skipping.")
                continue
            if acceptor_id not in self.acceptors:
                print(f"[PairRegistry] Warning: acceptor '{acceptor_id}' not in molecules.json — skipping.")
                continue

            pair = self._build_pair(
                donor=self.donors[donor_id],
                acceptor=self.acceptors[acceptor_id],
                literature_R0=float(entry["literature_R0_nm"]),
                kappa_squared=float(entry.get("kappa_squared", 0.667)),
                r_min_nm=float(entry.get("r_min_nm", 3.5)),
                r_max_nm=float(entry.get("r_max_nm", 9.5)),
                Kd_base_nM=float(entry.get("Kd_base_nM", 5.0)),
                notes=entry.get("notes", ""),
            )
            self.pairs.append(pair)
            seen.add(pair.pair_id)

        # 2. Auto-generate remaining valid pairs
        #    Criterion: donor emission peak < acceptor absorption peak + 80 nm
        #               AND spectral_separation > -20 nm
        for donor in self.donors.values():
            for acceptor in self.acceptors.values():
                pid = self._make_pair_id(donor.id, acceptor.id)
                if pid in seen:
                    continue  # already have this pair from predefined
                sep = acceptor.absorption_peak_nm - donor.emission_peak_nm
                if sep <= -20.0:
                    continue  # spectroscopically unreasonable
                if donor.emission_peak_nm >= acceptor.absorption_peak_nm + 80.0:
                    continue  # donor emits well past acceptor — wrong direction

                pair = self._build_pair(
                    donor=donor,
                    acceptor=acceptor,
                    literature_R0=None,
                    notes="Auto-generated pair",
                )
                if pair.is_valid:
                    self.pairs.append(pair)
                seen.add(pid)

    def _sort_by_compatibility(self) -> None:
        """Sort self.pairs by compatibility_score descending."""
        self.pairs.sort(key=lambda p: p.compatibility_score, reverse=True)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_pair(self, pair_id: str) -> PairRecord | None:
        """Return a PairRecord by pair_id, or None if not found."""
        for p in self.pairs:
            if p.pair_id == pair_id:
                return p
        return None

    def top_n(self, n: int) -> list[PairRecord]:
        """Return the top-n pairs by compatibility score."""
        return self.pairs[:n]

    def valid_pairs(self) -> list[PairRecord]:
        """Return all valid pairs."""
        return [p for p in self.pairs if p.is_valid]

    def list_pairs(self) -> None:
        """Print a formatted table of all pairs to stdout."""
        hdr = (
            f"{'#':>3}  {'Pair ID':<42}  "
            f"{'R0_eff':>7}  {'R0_lit':>7}  {'J(M-1cm-1nm4)':>14}  "
            f"{'Sep(nm)':>7}  {'Compat':>6}  {'Valid':>5}"
        )
        print(hdr)
        print("-" * len(hdr))
        for i, p in enumerate(self.pairs, 1):
            lit = f"{p.R0_literature_nm:.2f}" if p.R0_literature_nm is not None else "  —  "
            print(
                f"{i:>3}  {p.pair_id:<42}  "
                f"{p.R0_effective_nm:>7.2f}  {lit:>7}  "
                f"{p.J:>14.3e}  {p.spectral_separation_nm:>7.1f}  "
                f"{p.compatibility_score:>6.3f}  {'Yes' if p.is_valid else 'No':>5}"
            )
        print(f"\nTotal pairs: {len(self.pairs)}")
