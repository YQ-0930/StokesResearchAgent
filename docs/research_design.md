# Research design and experiment protocol

## Main hypothesis

At high pillar packing ratio, the throat width `w=(1-2*kappa)/m` becomes the controlling geometric scale. The paper uses this scale in the pressure inverse-sum. Its own discussion warns that the close-packing limit deteriorates because the throat/corner fluid is not captured by the inscribed-ball restriction construction. A controlled experiment is therefore to alter the exponent and regularization of the throat scale and measure the resulting FGMRES robustness.

## Independent variables

- `kappa`: fixed during one campaign; default 0.48.
- `m`: default `[2, 4, 8]`.
- pressure scale family and parameters: `alpha`, `constant`, `floor`.

## Controlled settings

Keep the geometry, mesh algorithm, finite-element pair, velocity AMG settings, pressure AMG settings, outer FGMRES tolerances/restart, boundary conditions, and true-residual check unchanged across candidates.

## Required reporting

For each candidate, report its exact scale formula, all tested `m`, mesh throat layers, velocity/pressure DOFs, iteration counts, PETSc convergence reason, true relative residual, mesh and solve times, and the objective score. Do not compare iteration counts from different meshes if one fails the throat-layer requirement.

## Follow-up if scale tuning fails

A negative result means this one-parameter scale family is insufficient. The next research stage should diagnose the pressure block itself (mass and Laplace component quality, AMG cycle count, pressure nullspace/pinning consistency, and Schur action), before introducing more complicated candidates. Any new method must be added as a new auditable family with a mathematical formula, unit checks, and a controlled comparison against the paper baseline.

## Benchmark already reported by the paper

Section 5.6 of the supplied paper reports:

| kappa | m=8 | m=16 |
|---:|---:|---:|
| 0.40 | 35 | 36 |
| 0.45 | 57 | 59 |
| 0.47 | 86 | 86 |
| 0.48 | 121 | 122 |
| 0.49 | 233 | 236 |

The reported near-coincidence across `m` is important: it means the paper already documents an approximately `m`-independent count at fixed `kappa` in this range. Its more visible difficulty is the sharp increase as `kappa` approaches `1/2`. Accordingly, this project will measure both (i) iteration-count spread across `m`, and (ii) reduction of the maximum iteration count at high `kappa` compared with the paper-scale baseline. Do not describe the first observation as a new contribution.
