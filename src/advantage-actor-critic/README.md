# Advantage Actor-Critic (A2C)

This project implements **Advantage Actor-Critic (A2C)** with **Generalized Advantage Estimation (GAE)** using PyTorch and Gymnasium's Lunar Lander with discrete actions. The policy acts in eight environments at once. After every 32 steps, the actor and the critic each take one gradient step, and the batch is discarded.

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
# About 13 minutes on one CPU core
uv run python src/advantage-actor-critic/01_advantage_actor_critic.py
```

`--seed` sets another random seed. The networks are small, so a CPU is enough. The script writes the training plot into this folder and the trained policy into `training_output_lunar_lander/discrete/`.

Watch the trained policy land:

```Bash
uv run python src/run-lunar-lander/LunarLander_in_Action_ONNX.py training_output_lunar_lander/discrete/advantage_actor_critic_lunar_lander/trained_a2c_2026-12-25_23-33.onnx
```

## 📊 Results

Mean reward of the final policy over 100 episodes that training never saw, always taking the most likely action. Lunar Lander counts as solved at 200.

| Settings | Seed 42 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Training steps |
|---|---|---|---|---|---|---|---|
| **This script** | 278.0 | 272.4 | 267.2 | 277.8 | 278.6 | 276.0 | 10 million |
| RL Baselines3 Zoo's values | 19.7 | -90.4 | 81.0 | - | - | - | 200,000 |
| Critic as slow as the actor (2e-4) | -137.0 | -139.6 | -140.9 | - | - | - | 10 million |
| `gae_lambda = 1.0` | 275.6 | 261.7 | 272.3 | - | - | - | 10 million |

The settings were chosen on seeds 42, 1 and 2. Seeds 3, 4 and 5 only check them. The last two rows change one value of the script.

What the tuning showed:

- **Critic learning rate**: this mattered most. With the same rate for both networks, longer training made the policy worse: the average reward rose at first and then fell to about -130. The critic's predictions were far behind the real returns, so its advantages misled the actor. The script's critic learns 25 times faster than its actor.
- **Training length**: with these settings, 3 million steps were enough for only one of three seeds (106.0, 121.1 and 226.5).
- **GAE**: with 32 steps per batch, `gae_lambda` 0.95 and 1.0 both solve the task. The difference is too small to call one better.

![Advantage Actor-Critic training](advantage_actor_critic_training_results.png)

## 📝 Notes

-   Make sure `swig` is installed before installing Box2D dependencies.    
-   Box2D environments may require additional system libraries depending on your OS.
