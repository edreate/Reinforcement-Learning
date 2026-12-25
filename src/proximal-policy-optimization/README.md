# Proximal Policy Optimization (PPO)

This project implements **Proximal Policy Optimization (PPO)** using PyTorch and Gymnasium's Lunar Lander with discrete actions. Actor and critic take many small gradient steps on every batch. The clipped objective removes the reward for moving an action's probability further than 20% away from the policy that collected the batch.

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
# About 4 minutes on one CPU core
uv run python src/proximal-policy-optimization/01_proximal_policy_optimization.py
```

`--seed` sets another random seed. The networks are small, so a CPU is enough. The script writes the training plot into this folder and the trained policy into `training_output_lunar_lander/discrete/`.

Watch the trained policy land:

```Bash
uv run python src/run-lunar-lander/LunarLander_in_Action_ONNX.py training_output_lunar_lander/discrete/proximal_policy_optimization_lunar_lander/trained_ppo_2026-12-26_00-35.onnx
```

## 📊 Results

Mean reward of the final policy over 100 episodes that training never saw, always taking the most likely action. Lunar Lander counts as solved at 200.

| Settings | Seed 42 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Training steps |
|---|---|---|---|---|---|---|---|
| **This script** | 279.6 | 281.1 | 280.5 | 280.7 | 281.4 | 280.3 | 2 million |
| RL Baselines3 Zoo's values | 272.8 | 255.6 | 256.0 | 258.8 | 263.9 | 276.3 | 1 million |
| Zoo's values, learning rate 1e-3 | 273.2 | 265.9 | 276.1 | 267.0 | 272.9 | 270.8 | 1 million |
| Zoo's values, 512 steps per environment | 259.9 | 258.1 | 272.7 | - | - | - | 1 million |
| Zoo's values, gamma 0.99 | 199.6 | 262.1 | 232.9 | - | - | - | 1 million |
| This script with `kl_threshold = 0.05` | 273.1 | 279.3 | 280.1 | - | - | - | 2 million |
| Learning rate 1e-3, 512 steps per environment | 245.6 | 259.8 | 225.7 | - | - | - | 500,000 |

The settings were chosen on seeds 42, 1 and 2. Seeds 3, 4 and 5 only check them.

What the tuning showed:

- **Training length**: the Zoo's values pass on every seed with 1 million steps. Twice as many raise the lowest of the six scores from 256 to 280, and the policy lands sooner. It is the only setting that differs from the Zoo's.
- **Gamma**: the high value of 0.999 matters. With 0.99, one of three seeds stayed just below 200.
- **Learning rate**: 1e-3 also works for 1 million steps, but the policy moves a little further on each batch, and the scores stay below those of 2 million steps with 3e-4.
- **Early stopping**: in some batches the KL divergence jumped from about 0.006 to between 0.05 and 0.1, and the average reward then fell for a few batches before it recovered. `kl_threshold = 0.05` prevented these jumps, but the final scores were not better.

![Proximal Policy Optimization training](proximal_policy_optimization_training_results.png)

## 📝 Notes

-   Make sure `swig` is installed before installing Box2D dependencies.    
-   Box2D environments may require additional system libraries depending on your OS.
