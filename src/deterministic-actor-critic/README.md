# DDPG and TD3

This project implements **Twin Delayed Deep Deterministic Policy Gradient (TD3)** and **Deep Deterministic Policy Gradient (DDPG)** using PyTorch and Gymnasium's Lunar Lander with continuous actions. The actor returns two exact numbers, one for the main engine and one for the side engines, and learns by following the critic's score uphill. One script covers both algorithms:

| `--algorithm` | Critics | Actor and target networks updated | Noise in the targets |
|---|---|---|---|
| `td3` (default) | 2, the lower score counts | at every second critic update | yes |
| `ddpg` | 1 | at every critic update | no |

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
# TD3, about 3 hours on one CPU core
uv run python src/deterministic-actor-critic/01_ddpg_and_td3.py
```

`--seed` sets another random seed. The script writes the training plot into this folder and the trained policy into `training_output_lunar_lander/continuous/`. There is one update per environment step, so a step takes much longer than in the on-policy scripts.

Watch the trained policy land:

```Bash
uv run python src/run-lunar-lander/LunarLander_in_Action_ONNX.py training_output_lunar_lander/continuous/td3_lunar_lander/trained_td3_2026-12-26_08-38.onnx
```

## 📊 Results

Mean reward of the final policy over 100 episodes that training never saw, acting without noise. Lunar Lander counts as solved at 200.

| Settings | Seed 42 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Training steps |
|---|---|---|---|---|---|---|---|
| **TD3, this script** | 262.5 | 281.6 | 284.1 | 276.2 | 279.0 | 273.7 | 500,000 |
| TD3, RL Baselines3 Zoo's values | 174.7 | 150.5 | 187.2 | - | - | - | 300,000 |
| TD3, Zoo's values, gamma 0.99 | 247.3 | 219.8 | 281.3 | - | - | - | 300,000 |
| TD3, Zoo's values, gamma 0.99, learning rate 3e-4 | 237.6 | 240.0 | 223.4 | - | - | - | 300,000 |

The settings were chosen on seeds 42, 1 and 2. Seeds 3, 4 and 5 only check them.

What the tuning showed:

- **Gamma**: the Zoo's 0.98 missed 200 on all three seeds. With 0.99, the points for a landing count more in the steps long before it, and all three pass.
- **Training length**: 500,000 steps instead of 300,000 raise the lowest of the three scores from 220 to 263. Single dips still occur along the way, but none of the six runs ended in one.

![TD3 training](td3_training_results.png)

## 📝 Notes

-   Make sure `swig` is installed before installing Box2D dependencies.    
-   Box2D environments may require additional system libraries depending on your OS.
