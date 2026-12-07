# Isolating Sensor Faults from Mechanical Events in Robot Joint Actuators

IEEE conference paper draft (IEEEtran, targeting IEEE/ASME AIM) on model-based fault detection and isolation for PMSM robot joint actuators: a back-EMF voltage residual isolates encoder faults, and a momentum observer detects collisions and payload changes.

## Contents

- `main.tex`, `refs.bib`: paper source and bibliography
- `main.pdf`: compiled draft
- `figures/`: simulation figures used in the paper
- `sim/`: simulation code (`actuator_sim.py`, `run_experiments.py`) and `results/` (all numbers quoted in the paper)

## Build

`IEEEtran.cls` (v1.8b) and `IEEEtran.bst` are included, so a plain TeX Live install is enough.

```
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Reproduce the simulations

```
cd sim
pip install numpy numba matplotlib
python run_experiments.py   # about 70 s, regenerates figures/ and results/
```

## Status

Work-in-progress draft. Simulation parameters are representative, not identified from the testbed, and the hardware results section is still a placeholder. `refs.bib` entries still need verifying.

## ARSO 2027 version (branch `arso-2027`)

Anonymized for double-blind review and reframed around safe reactions for robots
near people. The empty hardware section is replaced by a firmware-in-the-loop
(FIL) study: the actuator firmware runs unchanged against a simulated drive.
These are not hardware results, and the paper says so.

- `fil/results.json`: output of `host/scripts/analyze_fdi.py` from the testbed repo
- `python fil/make_fil_tex.py fil/results.json` regenerates `fil_table.tex` and
  `fil_macros.tex`, which `main.tex` reads

Make this repository private while the paper is under review, and don't submit
the same paper to another venue (e.g. AIM) at the same time.
