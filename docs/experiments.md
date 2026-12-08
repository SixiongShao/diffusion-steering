# Running and interpreting the experiments

Run the commands below from the project root. The project includes trained models and saved runs for exploring the results, along with a driver for generating new data and fitting the controllers. The [project overview](../README.md) introduces the benchmarks and findings.

## Set up Python

The verified environment uses 64-bit Python 3.14.6 on Windows and CPU execution. In PowerShell, create an environment and install the experiment dependencies.

```powershell
py -3.14 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
```

For analysis of saved runs alone, install `requirements-analysis.txt` in the environment. It pins NumPy and Matplotlib. The full requirements also pin PyTorch for the neural controller, POT for optimal transport, and SciPy for distance calculations and statistical summaries. On macOS or Linux, use `python3.14 -m venv .venv` and invoke `.venv/bin/python` wherever the examples use `& $py`.

## Run a study

Start with the smoke test to exercise data generation, training, fixed-time feedback evaluation, and a calibrated combined shock. It uses a small dataset and writes to `runs/smoke/`.

```powershell
& $py run_experiments.py --stage smoke
```

The full run fits all three base models and evaluates the neural and nearest-neighbor controllers. Repeated exact transport calculations over 256 weighted particles make this the expensive step. The worker count controls parallelism during shock and coverage evaluation.

```powershell
& $py run_experiments.py --out runs/full --workers 6
& $py analyze_results.py --input runs/full --out runs/full/analysis
```

To study shock adaptation with the included base models, select their checkpoints at the start of a separate run. The driver generates ordinary observations and fits the shock corrections using those fixed base models.

```powershell
& $py run_experiments.py --base-checkpoints reference/checkpoints --out runs/fixed-base --workers 6
```

### Experimental stages

Use `--stage NAME --out runs/full` to run a single stage after its prerequisites. The driver records progress in `run.json` and resumes a run when the same command is repeated. Use a fresh output directory when changing the protocol or the choice of base models.

| Stage | Depends on | What it does |
|---|---|---|
| `data` | — | Generate 144 training and 16 validation trajectories per benchmark, each with 256 particles and 160 decisions. Ordinary data use seed 1701. Also generate 32 held-out cluster populations for the midpoint intervention. |
| `train` | `data` | Fit one model per benchmark, with two width-64 SiLU layers and AdamW. Select the lowest validation MSE over 5,000 updates. Full fits use 12 PyTorch CPU threads. |
| `feedback` | `train` | At half the horizon, reweight the 32 cluster populations, hold time and positions fixed, and measure immediate changes in expert and student actions. |
| `shocks` | `train` | Fit a residual correction to the frozen base policy using up to 32 single-shock demonstrations. Compare the policies on 30 held-out populations per benchmark under zero, one, and two shocks. |
| `extend` | `shocks` | Extend the cluster demonstration libraries to 64 episodes and record five-shock test trajectories. |
| `budget` | `extend` | Extend the same cluster libraries to 128 episodes. Estimate the paired gain from doubling the budget using ten demonstration draws and a 95% Student’s *t* interval. |
| `coverage` | `extend` | On one fixed five-shock cluster trajectory, compare nearest-demonstration policies from 100 independently drawn libraries. Use 1,024 separate single-shock episodes to estimate how often a single episode covers the difficult decisions. |

## Analyze the saved results

```powershell
& $py analyze_results.py --check
```

With its defaults, the analysis reads `reference/` and writes to `results/`. The optional `--check` compares headline metrics to the precision reported in the study and cross-checks the saved summaries against the traces. Both tracking tables give spatial Wasserstein distance in units of **10⁻³**.

| Output | How to read it |
|---|---|
| `cluster_reweighting` | One cluster population before and after the full midpoint reweighting. Dot area encodes particle weight. |
| `shock_tracking` | Mean spatial error over time for the ordinary model and the 32- and 128-demonstration corrections. The shock panels show high-severity combined events. |
| `cluster_tracking_by_budget.csv` | Terminal error averaged over all event families and severities within each shock count. Positive paired gain means that the 128-demonstration model lowered error relative to 64. |
| `demonstration_coverage` | Distance from expert observations to the ordinary library and the fraction of augmented libraries with a coverage gap. The error bars give pointwise 95% Wilson intervals over library draws. |
| `affine_ridge_tracking.csv` | Terminal error for the ordinary and 32-demonstration models in the other two benchmarks. |
| `metrics.json` | Numerical results underlying the plots and tables, including the paired action changes and coverage counts. |

Each plot is available in PNG and PDF. For the figures and tables under their original report numbering, `python reproduce_report.py --check` writes them to `build/report/` in the active environment.

On the verified environment, a fresh fit reproduced the tensors and validation histories of all three base models. Independent reruns also matched an entire two-shock cluster trajectory for four neural policies and the five-shock trajectory for all five budgets in one nearest-neighbor library draw. The included traces support comparisons across the full collection of draws.
