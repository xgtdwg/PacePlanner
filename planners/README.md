# Planner implementation

The [table pipeline](../README.md) runs independently of this directory. These modules expose the per-replan computations for inspection and integration into a nuPlan simulation. They consolidate the original run-specific variants into parameterized functions. The original profiler, scheduling, cluster setup, private paths and model files are excluded. Reproducing wall-clock measurements from scratch requires comparable hardware and worker scheduling.

## Code map

| File | Role |
| --- | --- |
| [refine.py](refine.py) | Generate the nominal trajectory, differentiate once, edit ego noise and decode only a changed draw. Also implements random edits and the shared guidance objective. |
| [objective.py](objective.py) | Route advance and route departure, actor filtering, soft TTC and braking reserve. The horizon is the smaller of two seconds and remaining simulation time. |
| [selection.py](selection.py) | PDM evaluation of the pair, speed limits, safety gates, TTC priority and utility. The nominal candidate wins exact ties. |
| [flowdrive.py](flowdrive.py) | Eight Euler steps, eager and CUDA graph paths, plus a shared-prefix fork for gradient guidance. |
| [diffusion.py](diffusion.py) and [diffusion_cuda.py](diffusion_cuda.py) | Five DPM-Solver++ updates, final denoising, temperature 0.5, ego-only gradient and classifier guidance. |
| [nuplan_adapter.py](nuplan_adapter.py) | Adapter for initialized planners. Both candidate scorers use the first four seconds. Diffusion Planner returns its full eight-second trajectory. |

The PGNO score is route advance minus mean squared route departure, five times the soft TTC deficit and 0.05 times the braking penalty. The gradient is normalized by its RMS. A gradient RMS at or below 1e-10 leaves the draw unchanged. The random control uses the same eligibility test and RMS step with a Gaussian direction. The control seed is 1000520 plus the frame index. Planner seeds start at 520. Both planners retain their nominal trajectory as a fallback. There is no post-generation comfort repair.

## Optional checks

In an environment containing PyTorch, NumPy and Shapely 2, run the following from the repository root.

```sh
python -m planners.test_kernels
```

The CPU tests cover noise normalization, reproducibility of the random control, duplicate decode avoidance, route and collision terms, candidate priority, FlowDrive forks and the Diffusion Planner ego mask. They use small synthetic inputs. With the upstream Diffusion Planner package importable, also run the real solver with a small synthetic denoiser at both intervention indices.

```sh
python -m planners.test_solver
```

## Upstream inputs for new simulations

Use a separate simulator environment. The original workers used PyTorch 2.8.0 with CUDA 12.6 on an RTX 4090. The pinned NumPy environment at the repository root is only for table analysis.

- [FlowDrive](https://github.com/einsteinguang/flow_drive_planner/tree/06f941e3681a6a508b3e0e09ec35e2256ac26771) with its tuPlan Garage configuration and replacement PDM object manager. The FlowDrive checkpoint SHA-256 is `3c7533526574f174815d62598c52be05c2c9c9b3332d64b9109e0028f56cc6b2`.
- [Diffusion Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner/tree/a3a621f0b724c5fa6447f7a2fbaf9e0387bd35df) with the [EMA weights and configuration](https://huggingface.co/ZhengYinan2001/Diffusion-Planner/tree/main). The model SHA-256 is `7a441df91ebe1c912d8262010c40486da24f425f757e2b4228072e251ab67d45`. The args SHA-256 is `7e62b89a50953f133d55484777e54490f7f24e58feec1efcf696bcc7b91bdf10`.
- The nuPlan devkit, maps and scenario databases for the logs in the two manifests. Val14 uses logged traffic for NR and reactive IDM agents for R. Use the LQR tracker and kinematic bicycle motion model at 10 Hz.
- [interPlan](https://github.com/mh0797/interPlan/tree/a85024a48935c92ec0d7c2a8cc2e583d01514469) with the default benchmark, modified reactive traffic, modified tokens and category-specific score gates. The suffix following the base scene token identifies the modification.

## Integration point

Use the upstream planners' own feature extraction and initialization. For FlowDrive use the released wrapper with post mode 0, rendering and emergency braking off. For Diffusion Planner use EMA, a 20-pose two-second past and an 80-pose eight-second future. Make FlowDrive and its PDM dependencies importable for both integrations.

After calling the upstream planner's `initialize` for a scenario, attach a new callable once for that scenario. For example, the selected Diffusion Planner PGNO configuration is

```python
from planners.nuplan_adapter import attach

compute = attach(planner, scenario, family="dp", method="pgno", strength=0.25)
trajectory = compute(current_input)
```

Supply a fresh planner input from the simulator on each replan. Run one scenario at a time per worker. Use `fd` or `dp` for family. Use `vanilla` with strength 0, `pgno` or `random` with an RMS step, or `guidance` with a strength and zero-based index. The full settings are in [runs.csv](../data/runs.csv). For the matched comparison, choose the settings on the 100 tuning cases before reporting the other 235. For new results, record each official scalar score, total planner time and actual call count per drive.

The exported adapters are reference integrations. The solver and kernel tests do not run the full upstream simulator or verify GPU timing. The measured tables use the archived experiments.
