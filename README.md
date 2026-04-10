# Unified QD-FRET HIV-1 Nef Biosensor Simulator

A **molecule-specific, pair-aware** computational simulation platform for
quantum dot FRET-based detection of **HIV-1 Nef** protein. The system integrates
protein biophysics, probabilistic binding models, FRET photophysics, realistic
noise, and machine learning classification — all in one unified pipeline.

> **DISCLAIMER:** This is a research and educational simulation only. It is not
> validated for clinical or diagnostic use. All results are synthetic and do not
> represent experimental measurements or clinical performance.

---

## What This System Does

```
HIV-1 Nef protein features
    → Probabilistic binding model (Debye-Hückel electrostatics + hydrophobicity)
    → Effective donor-acceptor distance (Langmuir / Hill mapping)
    → Pair-specific FRET efficiency  E = 1/(1+(r/R₀)⁶)
    → Donor + acceptor fluorescence signals
    → Family-specific noise (blinking, photodegradation, matrix effects, corona)
    → Synthetic dataset per pair
    → ML classification (LR + RF + GB per pair)
    → Pair ranking by AUC + SNR + dynamic range + LOD + compatibility
    → 42 publication-ready figures
```

---

## Project Structure

```
.
├── config.py              Central configuration (all parameters)
├── molecules.py           Donor/acceptor dataclasses and JSON loader
├── physics.py             Spectral overlap J, Förster R0, FRET E(r)
├── pair_registry.py       Pair builder, compatibility scoring, pair table
├── protein_features.py    HIV-1 Nef and background protein feature sampling
├── binding_model.py       Probabilistic Kd(protein, QD) → binding → distance
├── simulation.py          Stochastic per-pair signal simulation
├── dataset.py             Records → DataFrames, stratified splits, CSV export
├── model.py               Per-pair ML training and evaluation
├── ranking.py             Multi-objective pair ranking engine
├── plots.py               42 publication-ready matplotlib/seaborn figures
├── main.py                CLI entry point
│
├── molecules.json         Molecule library (8 donors, 9 acceptors)
├── pairs.json             15 pre-defined pairs with literature R0 values
├── requirements.txt       Python package dependencies
│
└── outputs/
    ├── data/
    │   ├── {pair_id}/     full.csv, train.csv, val.csv, test.csv per pair
    │   └── all_pairs_merged.csv
    ├── figures/
    │   ├── per_pair/{pair_id}/   6 plots per pair
    │   └── comparison/           6 cross-pair comparison plots
    ├── models/{pair_id}/  3 .joblib classifiers per pair
    └── reports/{pair_id}/ evaluation.json per pair
```

---

## Installation

```bash
# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

**Requires Python ≥ 3.10.** No GPU needed. Runs in ~13 s on a laptop.

---

## Quick Start

```bash
# Full pipeline — top 6 pairs, 1500 samples each (fast)
python main.py --top-n 6 --n-samples 1500

# All 15 predefined pairs, 2000 samples each (default)
python main.py

# List all available pairs and exit
python main.py --list-pairs

# Physics + data only, no ML or plots
python main.py --top-n 6 --no-ml --no-plots --n-samples 500
```

---

## Command-Line Options

| Flag | Default | Description |
|------|---------|-------------|
| `--top-n N` | all | Limit to top-N pairs by compatibility score |
| `--list-pairs` | off | Print pair table and exit |
| `--no-ml` | off | Skip machine learning training |
| `--no-plots` | off | Skip figure generation |
| `--n-samples N` | 2000 | Samples to simulate per pair |
| `--seed N` | 42 | Random seed |
| `--output-dir DIR` | `outputs/` | Output directory |
| `--molecules FILE` | `molecules.json` | Molecule library path |
| `--pairs FILE` | `pairs.json` | Pairs library path |

**Examples:**

```bash
# Larger dataset, different seed
python main.py --top-n 8 --n-samples 5000 --seed 7

# Sigmoid binding model
python main.py --top-n 4 --n-samples 2000

# Skip plots for faster iteration
python main.py --top-n 10 --n-samples 1000 --no-plots
```

---

## Molecule Library

### QD Donors

| ID | Display Name | Family | Em. Peak (nm) | QY | R0 range (nm) |
|----|-------------|--------|-------------|-----|----------------|
| `CdSe_ZnS_525` | CdSe/ZnS QD 525 nm | CdSe/ZnS | 525 | 0.65 | ~5–6 |
| `CdSe_ZnS_565` | CdSe/ZnS QD 565 nm | CdSe/ZnS | 565 | 0.60 | ~5–7 |
| `CdSe_ZnS_605` | CdSe/ZnS QD 605 nm | CdSe/ZnS | 605 | 0.70 | ~6–7 |
| `CdSeTe_ZnS_705` | CdSeTe/ZnS QD 705 nm | CdSeTe/ZnS | 705 | 0.50 | ~6–7 |
| `CsPbBr3` | CsPbBr3 Perovskite QD | perovskite | 516 | 0.90 | ~5–6 |
| `CsPbI3` | CsPbI3 Perovskite QD | perovskite | 685 | 0.65 | ~5–6 |
| `Cs2AgBiBr6` | Cs₂AgBiBr₆ Double Perovskite | double_perovskite | 570 | 0.06 | ~4–5 |
| `CQD_blue` | Carbon QD (~450 nm) | carbon_QD | 450 | 0.35 | ~3–5 |

### Dye Acceptors

| ID | Display Name | Family | Abs. Peak (nm) | ε (M⁻¹cm⁻¹) | Photostability |
|----|-------------|--------|----------------|-------------|----------------|
| `Cy3` | Cy3 | cyanine | 550 | 150,000 | ★★☆☆☆ |
| `Cy5` | Cy5 | cyanine | 649 | 250,000 | ★★☆☆☆ |
| `Cy7` | Cy7 | cyanine | 743 | 200,000 | ★☆☆☆☆ |
| `Alexa555` | Alexa Fluor 555 | alexa | 555 | 155,000 | ★★★★☆ |
| `Alexa647` | Alexa Fluor 647 | alexa | 650 | 270,000 | ★★★★★ |
| `Alexa750` | Alexa Fluor 750 | alexa | 749 | 290,000 | ★★★★☆ |
| `Rhodamine6G` | Rhodamine 6G | rhodamine | 530 | 116,000 | ★★★☆☆ |
| `TexasRed` | Texas Red | rhodamine | 589 | 85,000 | ★★★☆☆ |
| `ATTO647N` | ATTO 647N | atto | 644 | 150,000 | ★★★★★ |

---

## Scientific Model

### 1 · Protein Feature Sampling

HIV-1 Nef (UniProt P18801) is modelled using its known physicochemical properties:
- **pI** ~ 5.85 ± 0.15 (acidic, negatively charged at pH 7.4)
- **GRAVY** ~ −0.38 ± 0.05 (moderately hydrophilic)
- **MW** ~ 27.2 ± 0.5 kDa
- **Net charge at pH 7.4** ~ −6 ± 1

Background serum proteins are sampled from a broader distribution (pI 7 ± 1.5, MW 50 ± 25 kDa) to represent the matrix in which Nef would be detected.

### 2 · Probabilistic Binding Model

The effective dissociation constant Kd is modulated by protein–QD surface interactions:

```
K_d,eff = K_d,base × (1 + Δ)

Δ = w_elec × (protein_charge × QD_surface_charge) × exp(-I/300)
  + w_hydro × (-protein_hydrophobicity × QD_hydrophobicity)
  + w_pH   × |pH_env - pI_protein|

|Δ| ≤ 0.8  (physical clamp)
```

where *I* is ionic strength (mM) and the exponential applies Debye–Hückel screening.

Binding probability follows the Langmuir isotherm:

```
P_bind = [Nef] / (K_d,eff + [Nef])
```

### 3 · Spectral Overlap and Förster Radius

Donor emission and acceptor absorption spectra are modelled as Gaussians and integrated on a shared 300–900 nm grid:

```
J = ∫ f_D(λ) · ε_A(λ) · λ⁴ dλ    [M⁻¹ cm⁻¹ nm⁴]

R₀⁶ = 8.793×10⁻¹¹ · κ² · Φ_D · J / n⁴    [nm⁶]
R₀ = (R₀⁶)^(1/6)    [nm]
```

Where κ² = 0.667 (dynamic random orientation), n = 1.33 (aqueous buffer).

Literature R₀ values override computed ones when available.

### 4 · FRET Efficiency

```
E = 1 / (1 + (r / R₀)⁶)
```

Donor-acceptor distance *r* is mapped from binding probability:

```
r = r_max − (r_max − r_min) × P_bind + ε_r
ε_r ~ N(0, 0.3 nm)   [positional noise]
```

### 5 · Fluorescence Signal

```
I_D = I_D,max × (1 − E)
I_A = I_A,max × E + f_direct × I_A,max
Ratio = I_A / I_D
```

Reference intensities are scaled by pair-specific QY and extinction coefficient.

### 6 · Family-Specific Noise

| Source | CdSe/ZnS | Perovskite | Double Perovskite | Carbon QD |
|--------|----------|------------|-------------------|-----------|
| Blinking ON fraction | 0.68–0.72 | 0.82–0.88 | 0.60 | 0.95 |
| Photodegradation (s⁻¹) | 0.001 | 0.006–0.008 | 0.0025 | 0.0002 |
| Matrix effect prob. | 12% | 18% | 20% | 8% |
| Protein corona prob. | 6% | 10% | 12% | 4% |
| Bio. noise (σ) | 0.08 | 0.12 | 0.15 | 0.07 |

### 7 · Pair Compatibility Scoring

```
compat = 0.30 × tanh(J / J_ref)          # spectral overlap
       + 0.20 × min(R₀/10, 1)            # Förster radius
       + 0.15 × stability_photostability  # photostability
       + 0.10 × blinking_ON_fraction      # blinking
       + 0.15 × sigmoid(Δλ − 10 nm)      # spectral separation
       + 0.10 × donor_stability_in_buffer # stability
```

### 8 · Pair Ranking Score

```
rank_score = 0.30 × AUC_best
           + 0.20 × tanh(SNR / 10)
           + 0.20 × min(ΔRatio / 5, 1)
           + 0.15 × compatibility_score
           + 0.15 × (1 − LOD_nM / 10)
```

---

## Outputs

### Per-Pair Figures (6 per pair)

| Figure | Content |
|--------|---------|
| `*_spectral_overlap.png` | Donor emission + acceptor absorption + overlap shaded |
| `*_fret_curve.png` | Theoretical E(C) with class zone shading |
| `*_signal_curves.png` | I_D, I_A, I_A/I_D ratio vs [Nef] |
| `*_signal_distributions.png` | Histograms of FRET efficiency and ratio by class |
| `*_binding.png` | Binding probability scatter vs [Nef] |
| `*_roc.png` | ROC curves for all 3 classifiers |

### Comparison Figures (6 global)

| Figure | Content |
|--------|---------|
| `ranking_leaderboard.png` | Horizontal bar chart of rank scores by pair |
| `compatibility_heatmap.png` | Donor × acceptor compatibility matrix |
| `R0_comparison.png` | Computed vs literature R₀ scatter (validation) |
| `protein_features.png` | pI, GRAVY, MW, charge distributions by class |
| `confusion_matrices.png` | Best-model confusion matrices for top pairs |
| `feature_importance_best.png` | Feature importance for top-ranked pair |

### Data Files

| File | Description |
|------|-------------|
| `data/{pair_id}/full.csv` | All 2000 samples for this pair |
| `data/{pair_id}/train.csv` | 70% training split |
| `data/{pair_id}/val.csv` | 15% validation split |
| `data/{pair_id}/test.csv` | 15% test split |
| `data/all_pairs_merged.csv` | All pairs concatenated |

### Feature Columns (26 per sample)

Protein features: `protein_pI`, `protein_gravy`, `protein_mw_kda`, `protein_charge`, `protein_hydrophobicity`

Binding: `binding_probability`, `effective_kd_nM`

FRET physics: `donor_acceptor_distance`, `fret_efficiency`, `R0_nm`, `spectral_overlap_J`

Signal: `I_donor`, `I_acceptor`, `fluorescence_ratio`, `signal_score`, `background`

Molecule properties: `qd_emission_peak`, `qd_quantum_yield`, `qd_blinking_on_fraction`, `qd_stability`, `dye_abs_peak`, `dye_extinction_coeff`, `dye_photostability_rank`, `dye_ph_sensitivity`, `compatibility_score`, `noise_level`

---

## Extending the System

### Add a new donor QD

Edit `molecules.json`, add a new entry to the `donors` array with all required fields, then rerun. No Python code changes needed.

### Add a new acceptor dye

Edit `molecules.json`, add to the `acceptors` array.

### Add a pre-defined pair with a literature R₀

Edit `pairs.json`, add an entry with `donor_id`, `acceptor_id`, `literature_R0_nm`.

### Use the sigmoid binding model

```bash
python main.py --top-n 6  # edit config.py: distance.use_sigmoid = True
```

Or override `cfg.distance.use_sigmoid = True` in `config.py`.

### Swap in a neural network

Replace the scikit-learn Pipeline factories in `model.py → _make_*()` with any estimator implementing `fit` / `predict_proba`.

---

## Assumptions and Limitations

1. **Gaussian spectra** — Emission and absorption lineshapes are approximated as Gaussians. Real spectra have asymmetry and vibronic structure.

2. **Equilibrium binding** — The model uses equilibrium Langmuir isotherm. Kinetic effects (kon, koff) and rebinding are not modelled.

3. **Static orientation factor** — κ² = 0.667 (dynamic random averaging). Fixed-geometry assemblies would require a different value.

4. **Single binding site** — One Nef molecule per QD-aptamer complex. Multivalency and avidity are not modelled.

5. **Perovskite stability** — CsPbBr3/CsPbI3 aqueous instability is modelled as enhanced photodegradation and matrix effects. Real encapsulation chemistry (silica shell, polymer coating) would change this substantially.

6. **Synthetic data** — All samples are generated by the biophysical model. The ML classifiers are trained and evaluated on synthetic data only.

7. **LOD estimate** — LOD is estimated from the theoretical FRET curve as the Nef concentration where E > μ_neg + 3σ_neg. This is a theoretical estimate, not an experimentally validated detection limit.

8. **No inner filter effects** — Concentration-dependent reabsorption and self-quenching are not modelled.

9. **Background protein model** — Negative samples use a generic serum protein distribution, not a specific matched interference matrix.

---

## References

- Förster, T. (1948). *Ann. Phys.*, 437, 55–75.
- Clapp, A. R. et al. (2004). *J. Am. Chem. Soc.*, 126, 301–310. (QD-FRET bioassays)
- Medintz, I. L. et al. (2005). *Nat. Mater.*, 4, 435–446. (QD biosensors)
- Algar, W. R. et al. (2012). *ACS Nano*, 6, 11044. (QD-FRET multiplexing)
- Pan, J. et al. (2021). *Nat. Commun.*, 12, 979. (CsPbBr3 FRET assemblies)
- HIV-1 Nef (UniProt P18801): molecular weight, pI, sequence properties.
