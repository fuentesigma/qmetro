# Evolution loops in quantum sensing

Code for the computed figures of "Quantum sensing with a driven oscillator that returns
to the vacuum", J. Fuentes Aguilar.

    pip install numpy scipy matplotlib
    python fig1.py     # Figure 1, concept.pdf
    python figs.py     # Figures 4, 5 and 6: design.pdf, bound.pdf, comparison.pdf

Figures 2 and 3 are TikZ drawings in the manuscript.

`loopkit.py` holds the propagator, the degree-one family beta(t), the Gram matrix and the
three bounds, the matched signal, and the open-system covariance. `style.py` is the shared
figure style. Figures are written to the working directory.
