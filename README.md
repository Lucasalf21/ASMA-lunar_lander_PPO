# Custom Lunar Lander — PPO Agent

A PPO agent trained to land on a pad that moves between episodes. The [custom Gymnasium environment](envs/custom_lunar_lander.py) rebuilds the terrain, gives the agent the pad coordinates, and shapes the reward around the actual landing zone. A [finite-fuel wrapper](envs/finite_fuel_wrapper.py) limits thruster use.

A trained checkpoint comes with the project, so the demo starts without a training run. The [evaluation script](evaluate.py) compares it with a random policy and reports performance by pad position.

**Team G2** · Rodrigo Ribeiro, Lucas Alfonsi, Nuno Fernandes.

## Key Features

- **Random landing pad** — the pad spawns in a different position each episode (chunks 2–8), forcing the agent to generalise
- **Corrective reward shaping** — fixes the parent environment's shaping signal to point at the actual pad, not the screen centre
- **Precision landing bonus** — Gaussian-shaped reward for landing close to the pad centre
- **4 parallel training environments** with different seeds for diverse experience
- **Automatic evaluation** — 50-episode benchmark with reports and plots after training
- **Hyperparameter benchmarking** — configurable via CLI with auto-organised output folders

---

## Experimental results

The [project presentation](ASMA_G2_project2_presentation.pdf) reports a comparison of PPO hyperparameters over three training seeds (0, 42 and 99), using 50 evaluation episodes. One configuration (2,048 rollout steps, batch size 64, learning rate 0.001, entropy coefficient 0.05) achieved mean return **208.11 ± 47.92** and a solved rate of **48% ± 14%** across seeds. These historical team results illustrate the variability between training runs; they do not establish that every configuration reliably solves the environment.

## Setup

Use Python 3.12. The install command uses the Gymnasium and Stable-Baselines3 versions recorded in the bundled checkpoint. The project also needs Box2D and Pygame. On Ubuntu or Debian, install `build-essential` and `swig` if Box2D needs to build from source.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the included model

From the repository root:

```bash
python main.py --episodes 3 --no-display
python main.py --evaluate --no-display
```

The CLI uses a locally trained model for the selected configuration if one exists. Otherwise it uses the bundled checkpoint for the custom environment. Pass `--model-path` to choose a checkpoint explicitly. Omit `--no-display` to watch an episode. Evaluation writes a report and plots under `logs/`.

```bash
python main.py --random --no-display
python main.py --train --no-display
python main.py --train --no-display --original-env
```

See the [project presentation](ASMA_G2_project2_presentation.pdf).

## CLI Reference

### Mode Flags

| Flag | Description |
|------|-------------|
| `--train` | Train a new PPO agent, then run demo episodes + automatic evaluation |
| `--evaluate` | Run a comprehensive 50-episode evaluation on an existing model |
| `--random` | Run a random-action baseline (for comparison) |
| `--original-env` | Run against the original Gymnasium LunarLander environment instead of the custom wrapper |
| *(no flag)* | Load and run an existing trained model |

### General Options

| Flag | Default | Description |
|------|---------|-------------|
| `--timesteps N` | `500000` | Total training timesteps |
| `--episodes N` | `5` | Number of demo episodes to render after training |
| `--seed N` | `42` | Random seed for reproducibility |
| `--model-path PATH` | *(auto)* | Explicit path to save/load the model (overrides auto-naming) |
| `--no-display` | off | Run headless (no render window) — use for remote servers |
| `--continue` | off | Continue training from an existing model instead of starting fresh |
| `--eval-episodes N` | `50` | Number of episodes for the comprehensive evaluation |
| `--baseline TAG` | *(random)* | Compare with a previously trained model selected by its config tag in the same environment |

### Hyperparameters (for benchmarking)

| Flag | Default | Suggested Values | Description |
|------|---------|-----------------|-------------|
| `--n-steps N` | `2048` | 1024, 2048, 4096 | Rollout length per env per PPO update |
| `--batch-size N` | `64` | 64, 128, 256 | Minibatch size for SGD |
| `--lr FLOAT` | `3e-4` | 1e-4, 3e-4, 1e-3 | Learning rate for Adam optimiser |
| `--ent-coef FLOAT` | `0.01` | 0.0, 0.01, 0.05 | Entropy coefficient (exploration) |
| `--lr-decay` | off | — | Linear LR decay from `--lr` → 0 over training |

When `--original-env` is set, the run uses the stock LunarLander environment and writes outputs under an `orig_...` config tag so it stays separate from the custom-environment runs.

---

## Usage Examples

### Training

```bash
# Default config
python main.py --train --no-display

# Custom hyperparameters
python main.py --train --no-display --n-steps 1024 --batch-size 128 --lr 1e-3 --ent-coef 0.05

# With linear learning rate decay
python main.py --train --no-display --lr 3e-4 --lr-decay

# Longer training
python main.py --train --no-display --timesteps 1000000

# Continue training an existing model for more timesteps
python main.py --train --no-display --continue --timesteps 200000
```

### Evaluation

```bash
# Evaluate the default config model
python main.py --evaluate --no-display

# Evaluate a specific config
python main.py --evaluate --no-display --n-steps 1024 --batch-size 128 --lr 1e-3 --ent-coef 0.05

# Evaluate with more episodes for higher statistical confidence
python main.py --evaluate --no-display --eval-episodes 100

# Evaluate a model at a specific path
python main.py --evaluate --model-path models/ns1024_bs128_lr1e-03_ec0.05_s42/model
```

### Comparing Runs with TensorBoard

```bash
# Launch TensorBoard to compare all training runs side-by-side
tensorboard --logdir tensorboard/
```

---

## Hyperparameter Benchmarking

Each combination of hyperparameters generates a unique **config tag** (e.g. `ns1024_bs128_lr1e-03_ec0.05_decay_s42`) that is used to organise all outputs automatically:

```
models/
├── ns2048_bs64_lr3e-04_ec0.01_s42/          # Default config
│   ├── model.zip                        # Trained model
│   ├── best_model/                      # Best checkpoint (by eval reward)
│   ├── checkpoints/                     # Periodic checkpoints
│   └── eval_logs/evaluations.npz        # EvalCallback data (learning curve)
├── ns1024_bs128_lr1e-03_ec0.05_s42/         # Custom config
│   └── ...
├── ns2048_bs64_lr3e-04_ec0.01_decay_s42/    # With LR decay
│   └── ...

logs/
├── ns2048_bs64_lr3e-04_ec0.01_s42/          # Matching eval outputs
│   ├── evaluation_report_*.txt          # Human-readable report
│   ├── evaluation_report_*.json         # Machine-readable metrics
│   ├── episode_actions_*.json           # Step-by-step episode data
│   └── plots/
│       ├── reward_distribution_*.png    # Agent vs Random histogram
│       ├── success_per_chunk_*.png      # Per-pad-position performance
│       └── learning_curve_*.png         # Reward over training timesteps

tensorboard/
├── ns2048_bs64_lr3e-04_ec0.01_s42/          # TensorBoard logs per config
├── ns1024_bs128_lr1e-03_ec0.05_s42/
└── ...
```

### Example: Run a Grid Search

```bash
# Sweep over learning rates
for lr in 1e-4 3e-4 1e-3; do
    python main.py --train --no-display --lr $lr --timesteps 500000
done

# Sweep with LR decay
python main.py --train --no-display --lr 3e-4 --lr-decay

# Compare all runs
tensorboard --logdir tensorboard/
```

---

## Automatic Evaluation Report

After training (or with `--evaluate`), a **50-episode evaluation** runs automatically and produces:

1. **Mean Return ± Std** — primary performance metric
2. **Landing Success Rate (%)** — soft landing + solved (reward ≥ 200)
3. **Success Rate per Pad Chunk** — shows how performance varies with pad position
4. **Improvement over Random Baseline** — quantifies how much better the agent is
5. **Learning Curve** — reward over training timesteps when the evaluation callback logs are available

In a previously documented three-episode smoke test, the bundled agent scored above 200 in all three episodes and averaged **327.23** return. A separate three-episode run with the random policy averaged **−161.95**. The smoke test demonstrates basic checkpoint functionality, not robust performance. Use the default 50 episodes for a broader comparison.

---

## Custom Environment

The [`CustomLunarLander`](envs/custom_lunar_lander.py) extends Gymnasium's `LunarLander` class with:

| Feature | Description |
|---------|-------------|
| **Random pad position** | Landing pad spawns in chunk 2–8 each episode |
| **10-dim observation** | Original 8 dims + normalised pad x/y position |
| **Corrective shaping** | Fixes parent's reward to point at pad, not screen centre |
| **Precision bonus** | Up to +40 Gaussian reward for landing close to the pad centre |
| **Finite fuel** | 4,000 fuel units; main and side thrusters consume 12 and 7 respectively, and thrust is disabled when fuel runs out |
| **Robust crash detection** | Uses `game_over` physics flag instead of reward threshold |

### Observation Space (10 dimensions)

| Index | Description |
|-------|-------------|
| 0 | x position relative to **pad** (not screen centre) |
| 1 | y position relative to pad |
| 2 | x velocity |
| 3 | y velocity |
| 4 | Lander angle |
| 5 | Angular velocity |
| 6 | Left leg contact (0 or 1) |
| 7 | Right leg contact (0 or 1) |
| 8 | Pad x position (normalised, -1 to 1) |
| 9 | Pad y position (normalised) |
