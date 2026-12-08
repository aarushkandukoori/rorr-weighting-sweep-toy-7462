# Where a residuals on residuals regression puts its weight

A toy on synthetic data. Every unit shares one dose-response curve, the demo sweeps how treatment noise changes with a covariate, and it shows when a residuals-on-residuals regression drifts away from the average causal derivative, split into a weighting part and an evaluation point part.

Inspired by Lal et al., Estimating Representative Causal Effects with Double Machine Learning (arXiv:2506.07462). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/rorr-weighting-sweep-toy-7462/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Random seed for the simulation | 7 |
| Simulated units (count) | 20000 |
| Average causal derivative, Gaussian noise, c = 0 | 1.2915 |
| Population gap (RORR minus ACD), Gaussian, c = 0 | 0.0015 |
| Population gap (RORR minus ACD), Gaussian, c = -3 | -0.0028 |
| Population gap (RORR minus ACD), Gaussian, c = 3 | -0.5429 |
| Simulated gap, Gaussian, c = 0 | 0.0009 |
| Simulated gap, Gaussian, c = 3 | -0.5474 |
| Population gap (RORR minus ACD), skewed, c = 0 | -0.258 |
| Weighting part of the gap, skewed, c = 0 | 0.0 |
| Evaluation point part of the gap, skewed, c = 0 | -0.258 |
| Tool used to draw the figure | stdlib |

- In this toy, every unit shares the curve f(t) = 2 tanh(t). With Gaussian noise and constant spread (c = 0), the gap between the residuals-on-residuals (RORR) estimand and the average causal derivative was +0.0015, against an average causal derivative of 1.2915.
- With Gaussian noise the gap changed sign as c moved. It was +0.1517 at c = -2 and -0.5429 at c = 3, so weighting by conditional treatment variance can pull the estimate either way.
- With right-skewed noise and c = 0, the weighting part of the gap was +0.0000, yet the full gap was -0.2580. All of it came from the evaluation point part.
- Cross-fitted RORR on 20000 simulated units tracked the population values closely. For example, at c = 3 with Gaussian noise the simulated gap was -0.5474 and the population gap was -0.5429.
- With Gaussian noise, the largest difference between the RORR limit and the variance weighted slope was 0.00343 across the values of c tried.

## Limits

- This is a toy illustration on synthetic data the code generates, with one shared curve and a single knob c. It does not use the paper's data or settings.
- The simulation check uses one seed (7) and 20000 units with simple binned linear nuisance fits, so the simulated gaps carry some noise.
- It shows a pattern built into the toy by construction. It is not a test of the paper's method or results.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
