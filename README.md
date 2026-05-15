# Code accompanying *Evolution Loops in Quantum Sensing*

Jesús Fuentes Aguilar — University of Luxembourg
<jesus.fuentes@uni.lu>

This repository contains the two Python scripts used to produce the figures
of the manuscript *Evolution Loops in Quantum Sensing* (submitted to
*Discover Quantum Science*). No external data is required: every quantity is
computed by direct numerical evaluation of the analytical expressions derived
in the paper.

## Contents

- `design.py` — design chain for the degree-one polynomial family
  $\theta_\lambda$ at $\tau = 4\pi$. Produces `design.pdf`, the four-panel
  figure showing $\theta_\lambda$, the elastic field $\beta_\lambda$, the
  external flux $\Phi_{\mathrm{ext}}/\Phi_0$, and the transient rapidity
  $\rho$ for $\lambda \in \{0,\,5/12,\,5/6\}$.

- `comparison.py` — open-system Gaussian QFI for the loop and for unsqueezed
  and squeezed Ramsey protocols. Produces `comparison.pdf` (panels a and b:
  enhancement versus $\kappa\tau$ and QFI rate versus preparation overhead)
  and `bound.pdf` (exact enhancement compared with the rapidity ceiling along
  the family).

## Requirements

- Python 3.9 or newer
- NumPy (the scripts use `np.trapezoid` when available and fall back to
  `np.trapz`)
- Matplotlib

A minimal install is enough:

```
pip install numpy matplotlib
```

## Reproducing the figures

From inside this folder:

```
python design.py
python comparison.py
```

Each script writes its PDF figures to the current working directory and
prints to stdout the numerical values quoted in the manuscript (admissible
range of $\lambda$, peak rapidity $\rho_\ast$, enhancement at
$\lambda = 5/6$, bound tightness ratios).

## Citing

If you use this code, please cite the accompanying paper.
