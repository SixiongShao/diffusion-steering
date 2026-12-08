# Imitation Learning for Diffusion Steering Under Shocks

Can a controller learn how to steer a population by watching an expert, then recover when a shock pushes the population into an unfamiliar state?

Consider three groups of particles that diffuse and overlap in space. The expert tries to steer their shares of the total mass toward 20%, 50%, and 30%. Halfway through one trajectory, we increase group A’s share from 17.8% to 49.4% while keeping every particle in place. The expert switches from increasing A’s mass relative to C to decreasing it. A controller that has learned only the timing of the ordinary trajectory would give the same action before and after. This project uses interventions like this to test what an imitation learner has learned.

![The same cluster population before and after reweighting. Dot area represents particle weight. Group A gains mass while its particle positions stay fixed.](results/cluster_reweighting.png)

## How the experiments work

Each particle has a position and a weight. At each step an analytic expert observes a summary of the population and selects two action coefficients. A neural student learns this mapping from expert demonstrations. The simulator includes three benchmarks with different kinds of feedback.

| Benchmark | What the expert observes, alongside time |
|---|---|
| Affine | The weighted mean and variance of a one-dimensional cloud. |
| Curved ridge | How closely a two-dimensional cloud aligns with a target shape. |
| Interacting clusters | The relative masses of three labeled groups as they move through space. |

To teach recovery, we freeze the ordinary student and fit an additive correction from expert demonstrations containing **one shock**. A shock can redistribute weights, displace particles, or do both. At test time the expert and student start together and experience the same noise and shock maps. Each acts on its own evolving population. Their spatial Wasserstein distance (W₂) measures how far apart the two weighted distributions become.

## What we learned

- **The ordinary student responds to population feedback.** Across 32 held-out cluster populations, a moderate redistribution changed the expert’s first action by −0.573 and the student’s by −0.598 on average. With the strongest redistribution, the student overcorrected (−2.012 versus the expert’s −1.546).
- **Practice with one shock helped under two.** Across 30 paired cluster test populations, 64 single-shock demonstrations reduced mean terminal W₂ by 15.6% under one shock and 13.6% under two, relative to the ordinary student. Doubling the budget to 128 yielded a further 2.4% improvement under two shocks, with a paired confidence interval that included zero. [Tracking curves](results/shock_tracking.png) · [Results by budget](results/cluster_tracking_by_budget.csv)
- **Which demonstrations the student sees matters.** In a separate experiment, a student copied the action at the nearest demonstrated observation. On one fixed five-shock trajectory, 46 of 100 libraries of 64 added episodes covered every expert decision at the chosen radius. Their mean peak W₂ was 0.054, compared with 0.070 for the 54 libraries with a coverage gap. [Coverage plot](results/demonstration_coverage.png)

The theory addresses two aspects of these experiments. Under an incremental stability assumption, it bounds spatial tracking error in terms of action and weight discrepancies. For the nearest-demonstration student, it gives a sufficient tracking condition in terms of how well a library covers the observations along a fixed expert trajectory. [Technical report](docs/technical-report.pdf)

## Try the project

With a Python 3.14 environment active, these commands run a small experiment from the project root.

```sh
python -m pip install -r requirements.txt
python run_experiments.py --stage smoke
```

This trains small models for all three benchmarks, measures their fixed-time feedback, and tests a calibrated shock. Outputs go to `runs/smoke/`. You can also browse the saved results directly or use the experiment guide to run a full study. [Results](results/) · [Setup and experiment guide](docs/experiments.md)

The simulator and analytic experts are in [src/steering.py](src/steering.py). The [experiment runner](run_experiments.py) connects data generation, training, and evaluation. The [analysis script](analyze_results.py) turns saved runs into plots and tables. [Reference data and trained models](reference/) are included.

Sixiong Shao · ESE 6180, Learning for Dynamics and Control · University of Pennsylvania
