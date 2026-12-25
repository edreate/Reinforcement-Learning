# Trust Region Policy Optimization (TRPO)

This project implements **Trust Region Policy Optimization (TRPO)** using PyTorch and Gymnasium's Lunar Lander with discrete actions. The actor has no optimizer and no learning rate. For every batch, the conjugate gradient method computes the direction of its step, and a line search shortens the step until the KL divergence between the old and the new policy stays within a limit. The critic is trained with Adam.

## 📦 Installation

Install the required dependencies using one of the following methods.

### Option 1 – Using pip

```Bash
pip install swig "gymnasium[box2d]" jupyter numpy torch matplotlib onnx onnxscript onnxruntime
```

### Option 2 – Using uv (pip interface)

```Bash
uv pip install swig "gymnasium[box2d]" jupyter numpy torch matplotlib onnx onnxscript onnxruntime
```

### Option 3 – Using uv (project dependency management)

```Bash
uv add swig "gymnasium[box2d]" jupyter numpy torch matplotlib onnx onnxscript onnxruntime
```

## 🚀 Usage

Run the training from the repository's main folder:

```Bash
# About 9 minutes on one CPU core
uv run python src/trust-region-policy-optimization/01_trust_region_policy_optimization.py
```

`--seed` sets another random seed. The networks are small, so a CPU is enough. The script writes the training plot into this folder and the trained policy into `training_output_lunar_lander/discrete/`.

Watch the trained policy land:

```Bash
uv run python src/run-lunar-lander/LunarLander_in_Action_ONNX.py training_output_lunar_lander/discrete/trust_region_policy_optimization_lunar_lander/trained_trpo_2026-12-26_00-03.onnx
```

## 📊 Results

Mean reward of the final policy over 100 episodes that training never saw, always taking the most likely action. Lunar Lander counts as solved at 200.

| Settings | Steps per batch | Seed 42 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Training steps |
|---|---|---|---|---|---|---|---|---|
| **This script** (16 environments) | 8,192 | 285.1 | 263.4 | 284.7 | 285.2 | 282.5 | 224.6 | 3 million |
| RL Baselines3 Zoo's values (2 environments) | 1,024 | -56.7 | -17.4 | 138.5 | - | - | - | 200,000 |
| Zoo's values, only longer | 1,024 | 19.4 | 270.2 | 151.6 | - | - | - | 3 million |
| 8 environments | 4,096 | 277.0 | 265.0 | 223.3 | 284.7 | 280.7 | 270.1 | 3 million |
| 2 environments, 4,096 steps in each | 8,192 | 284.4 | 276.1 | 258.5 | - | - | - | 3 million |

The settings were chosen on seeds 42, 1 and 2. Seeds 3, 4 and 5 only check them.

What the tuning showed:

- **Batch size**: this mattered most. Only the number of environments and the training length differ from the Zoo's values. With 1,024 steps per batch, 3 million steps were enough for one of three seeds. With 4,096 or 8,192, every seed passed, although the policy was updated 4 or 8 times less often. Collecting the larger batch with more environments or with longer rollouts both worked.
- **4,096 or 8,192 steps**: both pass on all six seeds. The difference is too small to call one better.
- **Line search**: it accepted a step in every logged update of every run. The KL divergence was about 0.008 on average, below the limit of 0.01.

![Trust Region Policy Optimization training](trust_region_policy_optimization_training_results.png)

## 📝 Notes

-   Make sure `swig` is installed before installing Box2D dependencies.    
-   Box2D environments may require additional system libraries depending on your OS.
