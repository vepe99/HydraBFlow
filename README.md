# HydraBFlow — `stream_project` branch

Code for **compositional simulation-based inference of the Milky Way potential from stellar streams**
(Pal 5, NGC 3201, M68) and the rotation curve: <https://arxiv.org/abs/2607.20725>.

The branch is built on HydraBFlow, a [BayesFlow](https://bayesflow.org) + [Hydra](https://hydra.cc)
template for SBI pipelines (simulate → train → evaluate → tune, every run traceable through its saved
Hydra config). For the template itself, see [running.md](docs/running.md), [configuration.md](docs/configuration.md)
and [extending.md](docs/extending.md). For the stream code (AGAMA simulators, Gaia observation model, presets), see
[streams.md](docs/streams.md). Research history is in `CLAUDE.md` and [decisions_log.md](docs/decisions_log.md).

```bash
uv sync    # Python 3.12, JAX backend; GPU jobs pick a free card with autocvd
```

## Paper models at a glance

Inference is split into two levels:

- The **global** model infers the Galactic potential (7 parameters) from each stream and the rotation curve.
  The per-stream posteriors are then pooled compositionally, with the curve counted once.
- The **local** model infers each stream's progenitor (6 parameters), sampled ancestrally from the global posterior.

The frozen data, weights and figures are in **`data/data_paper/`**. That folder is on shared storage, not in git,
and its `README.md` has the full detail: every prior, every figure command, and how to map old paths.

> **Data and model availability.** The training set (14.6 GB) and the trained networks with their weights are not
> part of this repository. If you cannot recreate them with the commands below, or you want the exact paper versions,
> please contact the authors directly via the corresponding-author address in the
> [paper](https://arxiv.org/abs/2607.20725). We can share the final dataset, the model weights and the architecture files.

| | global: trial 14 of `tuningtest_2modal_bspline_core080_prog2026_study` | local: trial 1 of `stream_2modal_bspline_local_study` |
|---|---|---|
| infers | γ, q, log10 M200, ln c′, r_D, z_D, Σ_D (Sun's R0, UVW marginalized) | m_prog, t_end, v_r, d, μ_α*, μ_δ per stream \| globals |
| model preset | `stream_fusion_2modal_oldgrid` | `stream_fusion_2modal_oldgrid_local` |
| stream summary net | TST, dim 44, 6 blocks, 7 heads × 7, dropout 0 | TST, dim 32, 5 blocks, 4 heads × 16, dropout 0.05 |
| curve summary net | TST, dim 32, 5 blocks, 4 heads × 8, dropout 0.25 | same, warm-started from the global model |
| inference net | grouped diffusion, DiffusionTransformer 192 wide × 2 layers × 8 heads; modality dropout 0.5 | coupling flow, depth 10, affine, MLP 256 × 5, dropout 0.2 |
| training | 3e5 sims, 1000 epochs, batch 4096, LR 5e-4 | 3e5 sims, 500 epochs, batch 2048, LR 5e-4 |
| test set (333 groups) | RMSE / calib.: per stream 0.653 / 0.012, compositional 0.618 / 0.029 | Pal5 0.66 / 0.004, NGC3201 0.90 / 0.005, M68 0.85 / 0.003 |

Exact hyperparameters are in each run's `params.json`.

**Dataset.** The simulator is `stream_agama_spray_massloss_ibata_m200c_v4_prog2026`:
- AGAMA with a Chen+2024 particle spray, linear progenitor mass loss and 10³ particles per stream.
- Potential: bulge, gas disks, one exponential stellar disk, and a triaxial two-power halo parameterized by (M200, c).
- t_end ~ U[2, 5] Gyr for all three streams.
- Rotation curve sampled at the 19 Ou+2024 radii (noise is added at training time).

**Observation model** (`stream_global_streamfinder_bspline_core080`, shared by both levels):
1. The sky window and the observed member counts are applied, then Gaia DR3 errors and v_los masking.
2. Each stream becomes a **penalized B-spline track** (φ2, ϖ, μ_φ1, μ_φ2, v_los on a 20-point φ1 grid). The tracks
   are drawn in the published STREAMFINDER frame and fit on the central 80 % of the members.

Real data: the Ibata+2024 STREAMFINDER members in `assets/gaia/gaia_observed_streams_6Dwitherrors_cutNGC3201.npz`.

## Reproduce

```bash
P=data/data_paper; D=$P/training_data; SIM=stream_agama_spray_massloss_ibata_m200c_v4_prog2026
REAL=assets/gaia/gaia_observed_streams_6Dwitherrors_cutNGC3201.npz
params() { .venv/bin/python -c "import json,sys;print(' '.join(f'++{k}={v}' for k,v in json.load(open(sys.argv[1])).items()))" $1; }
```

**1. Dataset.** This is CPU work and is reproducible bit-for-bit. `scripts/create_spray_v4_p1e3_prog2026_dataset.sh`
wraps it with a memory watchdog.

```bash
export HYDRABFLOW_NUM_GPUS=0 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
S="simulator=$SIM data.data_dir=$D simulator.params.n_particles=1000 simulator.params.n_workers=100"
.venv/bin/python -m hydrabflow.pipeline.simulate_multistream $S data.n_simulations=333 data.chunk_size=111 \
  data.dataset_name=test_multistream_333.npz seed=7
.venv/bin/python -m hydrabflow.pipeline.simulate $S data.n_simulations=300000 data.chunk_size=1000 \
  data.dataset_name=training_data_300000.npz seed=2026
```

**2. Global model.** The same `G` overrides are used for training and evaluation.

```bash
eval "$(.venv/bin/autocvd -n 1)"; export CUDA_VISIBLE_DEVICES; R=outputs/paper_global14
G="simulator=$SIM model=stream_fusion_2modal_oldgrid composition=global adapter=stream_2modal \
 model.inference_network.params.missing_modality_prob=0.5 augmentation.params.resources_dir=assets/gaia \
 data.data_dir=$D seed=2026 eval=stream_compositional_masked $(params $P/models/global_trial14/params.json)"
SIMAUG="preprocessing=stream_global_log10_sumstats_2modal augmentation=stream_global_streamfinder_bspline_core080"
.venv/bin/python -m hydrabflow.pipeline.train $G $SIMAUG data.n_simulations=300000 training.n_epochs=1000 \
  training.batch_size=4096 hydra.run.dir=$R
.venv/bin/python -m hydrabflow.pipeline.evaluate $G $SIMAUG model_dir=$R data.n_simulations=333 \
  eval.test_dataset_name=test_multistream_333.npz eval.batch_size=8 eval.num_samples=1000 hydra.run.dir=$R/eval_sim
.venv/bin/python -m hydrabflow.pipeline.evaluate $G preprocessing=stream_real_global_log10 \
  augmentation=stream_real_global_streamfinder_bspline_core080 model_dir=$R data.real_data_path=$REAL \
  eval.num_samples=10000 eval.batch_size=32 eval.misspecification_reference=$R/eval_sim hydra.run.dir=$R/eval_real
# streams only / curve only: add "eval.observed_groups=[sim_summary]" or "[vcirc_kms]"
```

**3. Local model.** The curve network is warm-started from `$P/models/local_study_shared/warm/vcirc_kms.npz`, which
can be regenerated with `extract_backbones.py` in the same folder.

```bash
R=outputs/paper_local1; V=model.summary_network.params.backbones.vcirc_kms
L="simulator=$SIM model=stream_fusion_2modal_oldgrid_local composition=local adapter=stream_2modal_local \
 augmentation.params.resources_dir=assets/gaia data.data_dir=$D seed=2026 \
 training.standardize=[inference_variables,inference_conditions,summary_variables] \
 ++$V.summary_dim=32 ++$V.num_blocks=5 ++$V.num_heads=4 ++$V.embed_dim_per_head=8 ++$V.dropout=0.25 \
 ++model.summary_network.params.warm_weights.vcirc_kms=$P/models/local_study_shared/warm/vcirc_kms.npz \
 $(params $P/models/local_trial1/params.json)"
SIMAUG="preprocessing=stream_local_log10_sumstats_2modal augmentation=stream_global_streamfinder_bspline_core080"
.venv/bin/python -m hydrabflow.pipeline.train $L $SIMAUG data.n_simulations=300000 training.n_epochs=500 \
  training.batch_size=2048 hydra.run.dir=$R
.venv/bin/python -m hydrabflow.pipeline.evaluate $L $SIMAUG model_dir=$R data.n_simulations=333 \
  eval.test_dataset_name=test_multistream_333.npz hydra.run.dir=$R/eval_sim_333
.venv/bin/python -m hydrabflow.pipeline.evaluate $L preprocessing=stream_real_local_log10 \
  augmentation=stream_real_global_streamfinder_bspline_core080 data.real_data_path=$REAL \
  composition.global_run_dir=$P/models/global_trial14/eval_real model_dir=$R hydra.run.dir=$R/eval_real
```

The original runs came out of Optuna studies: `scripts/tune_bspline_core080_prog2026.sh` (global) and
`scripts/tune_local_bspline_prog2026.sh` (local).

## Paper figures

Outputs are in `data/data_paper/models/global_trial14/` (`G`) and `.../local_trial1/` (`L`). Most folders keep the
launcher (`run*.sh`, `launch.sh`) that made them. Exact arguments are in `data/data_paper/README.md`.

| figure / table | script |
|---|---|
| test-set recovery + calibration ECDF (`G/eval_sim/paper_plots`) | `scripts/plot_calibration_ecdf.py` |
| real-data corner: streams / curve / compositional, rotation-curve inset (`G/eval_real_50k`) | `G/run_modalities_50k*.sh` → `scripts/replot_global_corner.py` |
| results tables (`G/eval_real_50k/results_table*.tex`) | `G/eval_real_50k/derive_table.py`, `fmt_table.py` |
| rotation-curve PPC, total M200, enclosed mass M(<r) | `scripts/ppc_rotation_curve_ibata.py`, `posterior_total_m200.py`, `enclosed_mass_profile.py` |
| compositional gain + TARP, pooling gain | `scripts/score_compositional_gain.py`, `plot_pooling_gain.py` |
| masked vs naive compositional plan, bridge-d1 sweep | `G/plan_comparison/launch.sh` + `scripts/plot_plan_comparison.py`; `G/sweep_d1/launch.sh` + `scripts/d1_sweep_table.py` |
| seed variation | `G/varying_seed_results/{run,real}.sh`, `table.py` |
| leave-one-stream-out PPC | `G/run_leaveoneout_10k.sh` → `G/eval_real_10k_leaveoneout/run_loo_ppc*.sh` → `scripts/plot_loo_ppc.py` |
| summary-space / MMD misspecification | `scripts/plot_summary_space.py`, `plot_mmd_bf_default.py`, `mmd_local_per_stream.py` |
| local posterior corners with MMD inset (`L/eval_real/paper_plots`) | `scripts/plot_local_corner.py` |
| joint global × local 6D stream PPC | `local_study_shared/run_ppc_n500_paperplot.sh` → `scripts/ppc_joint_posterior.py --fit aug` + `ppc_obs_corner.py` |

The PPC scripts run on CPU only and use agama.

Two caveats:
- The local-results paragraph in `G/eval_real_50k/paper_text_updated.tex` is outdated (it used the particle local
  model). Use `L/local_posterior_paragraph.txt` instead.
- The "lenient" leave-one-out PPC used the particle local trial 6. Its weights were not archived; its posteriors
  and PPCs were.
