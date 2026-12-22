# StokesResearchAgent

**Autonomous numerical exploration of pressure preconditioners for Stokes flow in high-packing periodic pillar arrays.**

This project uses the uploaded paper and the user's existing DOLFINx/PETSc implementation as its numerical foundation. It is a fresh research-agent layer around the paper-reproduction solver, not a claim that a new robust method has already been found.

## 1. Research question

For a fixed, relatively large pillar-size ratio `kappa`, how does the right-preconditioned FGMRES iteration count change as the pillar-density parameter `m` increases? Can a modified pressure scale improve the maximum iteration count and reduce its variation across `m`?

The paper's pressure inverse-sum is

\[
\widehat S^{-1} \approx M_p^{-1} + \sigma^{-2}L_p^{-1},
\qquad \sigma_{paper}=(1-2\kappa)/m.
\]

The paper itself explains that its restriction-operator estimate degenerates as `kappa` approaches `1/2`, because fluid is concentrated in thin throats that the inscribed-ball construction does not resolve (Remark 1 / Figure 1 and Section 5.6). This motivates an empirical, throat-aware modification study. It does **not** imply the paper's theorem remains valid in the close-packing limit.

An important benchmark from the uploaded paper must be acknowledged: Section 5.6 reports, for `kappa=0.48`, 121 and 122 iterations at `m=8` and `m=16`; for `kappa=0.49`, it reports 233 and 236. Thus the paper already observes near-independence from `m` at fixed `kappa`, while the iteration count grows sharply as `kappa` approaches `1/2`. Our project must not claim that m-independence itself is a new discovery. The practical research question is whether the supplied implementation reproduces this behaviour and whether an altered throat-scale model can reduce the high-`kappa` iteration burden **without losing** the near-flat trend across `m`. Exact counts need not match because mesh and software details may differ.

## 2. What the agent can explore

The agent does not generate arbitrary Python code. It proposes parameterized candidates from a small, auditable family:

1. `paper_baseline`: `sigma = (1 - 2*kappa) / m`.
2. `power_law`: `sigma = c * (1 - 2*kappa)**alpha / m`.
3. `regularized_throat`: `sigma = c * max(1 - 2*kappa, floor)**alpha / m`.

The allowed search box is `alpha in [0.25, 1.75]`, `c in [0.4, 2.0]`, and (for regularized throat) `floor in [0.02, 0.20]`. These are **heuristic candidate families**, not theoretically established preconditioners. The baseline is run first. For each candidate, the same `kappa` and `m` list are used.

During each research run, the LLM receives the actual experiment records generated in the current run and uses them to propose the next parameter set. The research history is maintained within the current run and is not automatically restored from previous runs.Every candidate requires the user's explicit `APPROVE`. `REVISE` sends feedback back to the agent; `STOP` ends the research loop. The LLM cannot alter solver source files or run arbitrary shell commands.

## 3. Project structure

```text
StokesResearchAgent/
├── agent/
│   ├── controller.py          # research rounds, approval gate, decision log
│   ├── experiment_runner.py   # calls the DOLFINx solver and saves results
│   ├── llm_client.py          # DeepSeek-compatible JSON proposal client
│   └── policy.py              # candidate validation and objective function
├── results/                   # JSONL/CSV records created by real runs
├── reports/                   # generated PDF and figures
├── docs/                      # project notes
├── check_environment.py      # checks DOLFINx/PETSc/HYPRE/Gmsh/API dependencies
├── config.py                  # original mesh/solver configuration
├── geometry.py                # periodic circular pillars and boundary tags
├── mesh_builder.py            # Gmsh mesh and throat-layer diagnostics
├── stokes_problem.py          # Taylor-Hood P2-P1 Stokes weak form
├── pressure_preconditioner_paper.py
├── solver_paper_repro_final.py # baseline solver + selectable sigma model
├── run_agent.py               # main entry point
└── build_report.py            # PDF report generator
```

The original solver and geometry modules are retained as the starting point. `solver_paper_repro_final.py` has been minimally extended to accept a `method_spec`; when `family='paper'`, it computes the original paper scale. The pressure inverse-sum implementation itself remains the existing `AMG(Mp) + AMG(sigma_eff^2 Lp)` implementation.

## 4. Environment setup (macOS)

Use the existing DOLFINx environment that already has DOLFINx, PETSc, petsc4py, HYPRE, Gmsh, Basix and UFL installed. Do not try to replace that stack with a generic `pip install fenicsx`.

```bash
conda activate fenicsx-env
cd ~/Desktop/StokesResearchAgent
python -m pip install -r requirements.txt
```

Set the DeepSeek API key in the current Terminal session (replace the placeholder with your own key):

```bash
export DEEPSEEK_API_KEY="YOUR_DEEPSEEK_API_KEY"
```

The key is read from the environment and is never written to the project, CSV, JSONL or PDF. You can optionally set:

```bash
export STOKES_AGENT_MODEL="deepseek-chat"
export STOKES_AGENT_BASE_URL="https://api.deepseek.com"
```

## 5. Run in stages

### First: a small smoke test

**注意：** 项目当前附带一套已经完成的实验数据，保存在 `results/` 目录中。以下 smoke test 会向现有 CSV 和 JSONL 文件追加新的实验记录。如果希望保留本项目报告对应的原始实验数据，请不要直接在当前数据目录中运行 smoke test。建议在单独的项目副本中进行测试。

```bash
python check_environment.py
python -m unittest discover -s tests
python run_agent.py --kappa 0.48 --m 2 --rounds 1
```

The program first asks you to approve the paper baseline. It then runs the baseline, asks the LLM to propose a candidate, and waits for your approval before executing it. This verifies the geometry, mesh, solver, API and logging path without starting a large campaign.

### Then: the main campaign

```bash
python run_agent.py --kappa 0.48 --m 2 4 8 --rounds 5
```

This holds `kappa=0.48` fixed and tests `m=2,4,8` for the baseline and up to five LLM-proposed candidates. For another high-packing value, run a separate campaign, for example:

```bash
python run_agent.py --kappa 0.45 --m 2 4 8 --rounds 5
```

Do not mix different `kappa` values when interpreting a single fixed-`kappa` iteration-versus-`m` trend. The CSV records `kappa` explicitly.

### Generate the PDF

After the experiment campaign:

```bash
python build_report.py
```

Output: `reports/StokesResearchAgent_report.pdf`.

## 6. How success is evaluated

A candidate is considered valid only if **every** requested `m` case satisfies all of the following:

- the mesh throat-layer requirement is met;
- PETSc reports a positive convergence reason;
- the independently computed true relative residual is at most `1e-8`.

For valid candidates, the objective is

\[
J = N_{max} + 0.35(N_{max}-N_{min}) + 0.05\,\overline N.
\]

The maximum iteration count is primary; the spread across `m` is a secondary stability penalty. The project therefore has a two-part goal: retain a small spread as `m` increases, and reduce the high-`kappa` maximum count relative to the paper baseline. A failed solve or invalid mesh receives a failure score and is not treated as a low-iteration success. This is a transparent empirical ranking rule, not a theorem.

## 7. Important numerical interpretation

- The default research point is `kappa=0.48`, which is close to `1/2` but remains below it.
- The mesh generator uses local throat refinement and records actual throat-layer statistics. A nominal target size is not a substitute for checking the generated mesh.
- The finite-element pair is Taylor–Hood P2–P1; the outer method is right-preconditioned FGMRES with FieldSplit upper Schur; the velocity block and pressure components use HYPRE BoomerAMG.
- The boundary setup in the supplied numerical solver is parabolic inflow, traction-free outlet, and no-slip walls/pillar surfaces, consistent with the paper's numerical-experiment setup. It is not the homogeneous all-boundary-zero continuous model stated earlier in the paper.
- A good result for `m=2,4,8` is only evidence on this finite test set. It does not establish robustness for all `m`, all `kappa`, other obstacle shapes, or non-periodic arrays.
- The pressure-scale candidate family modifies only `sigma`. If it does not improve the results, that is still a meaningful negative result for this search family. The report should preserve unsuccessful rounds and explain them.

## 8. Output files

- `results/all_experiments.csv`: one row per completed `(method, kappa, m)` solve.
- `results/runs/<timestamp>_<method>/results.jsonl`: per-candidate raw records.
- `results/candidate_summary.jsonl`: candidate-level validity and objective score.
- `results/agent_decisions.jsonl`: approvals and agent round events.
- `reports/StokesResearchAgent_report.pdf`: generated report.

Keep these outputs together with the exact source version used for the runs. Do not manually edit raw experiment records.

## 9. Limitations and honest reporting

This project explores a constrained family of pressure-scale modifications. It does not implement a new throat-resolving restriction operator, prove spectral equivalence, or establish a universal close-packing theory. The supplied paper explicitly identifies the close-packing deterioration as outside the scope of its current restriction construction. The project is an undergraduate numerical research-agent demonstration: its essential deliverables are a functioning agent loop, reproducible solver experiments, traceable iteration decisions, and an honest report of both successful and unsuccessful attempts.

## 10. GitHub

When the project and PDF report are complete, create a personal GitHub repository and upload the project directory. Do not upload API keys. It is usually best not to upload the paper PDF itself unless you have permission to redistribute it; cite the paper in the README instead.
