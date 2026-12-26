# Soft Actor-Critic (SAC)

This project implements **Soft Actor-Critic (SAC)** using PyTorch and Gymnasium's Lunar Lander with continuous actions. The actor describes a random action, one mean and one spread for each of the two engines, and is rewarded for landing well while staying random. The temperature alpha sets the price of that randomness and is learned during training.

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
# About 1 hour on a laptop GPU (RTX 3000 Ada), or 2.5 hours next to other runs
uv run python src/soft-actor-critic/01_soft_actor_critic.py
```

`--seed` sets another random seed. The script writes the training plot into this folder and the trained policy into `training_output_lunar_lander/continuous/`. It uses an NVIDIA GPU if there is one, which was 2.7 times as fast here as one CPU core.

Watch the trained policy land:

```Bash
uv run python src/run-lunar-lander/LunarLander_in_Action_ONNX.py training_output_lunar_lander/continuous/soft_actor_critic_lunar_lander/trained_sac_2026-12-26_17-36.onnx
```

## 📊 Results

Mean reward of the final policy over 100 episodes that training never saw, acting without randomness. Lunar Lander counts as solved at 200.

| Training steps | Seed 42 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Seed 6 | Seed 7 | Seed 8 |
|---|---|---|---|---|---|---|---|---|---|
| **500,000, this script** | 277.3 | 257.6 | 275.4 | - | - | - | 263.8 | 278.5 | 274.3 |
| 300,000 | 270.6 | 271.5 | 272.3 | 257.2 | 268.1 | 278.1 | 249.5 | 196.5 | -4.5 |
| 200,000 | 258.9 | 7.0 | 271.9 | - | - | - | - | - | - |

All settings are RL Baselines3 Zoo's for this environment. Only the training length was varied.

What the runs showed:

- **Training length**: 500,000 steps pass on all six seeds tested. With 300,000 steps, seven of nine pass, with 200,000 two of three.
- **How a run fails**: the lander learns to hover instead of landing, and stays in the air until the time limit of 1,000 steps. In the two worst runs, the average reward of the last 25 episodes was still below 0 after 100,000 steps, when most successful runs already have 200 or more.
- **Temperature**: alpha falls from 1 to about 0.1 in the first 100,000 steps, and the entropy reaches its target of -2 after about 25,000.

![SAC training](soft_actor_critic_training_results.png)

## 📝 Notes

-   Make sure `swig` is installed before installing Box2D dependencies.    
-   Box2D environments may require additional system libraries depending on your OS.
