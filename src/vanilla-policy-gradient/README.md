# REINFORCE and Vanilla Policy Gradient

This project implements **REINFORCE** and **Vanilla Policy Gradient (VPG)** using PyTorch and Gymnasium's Lunar Lander with discrete actions. One script covers both. They differ only in the number that scores each action:

| `--action-score` | Algorithm | Score |
|---|---|---|
| `advantage` (default) | VPG | return after the action, minus the critic's prediction |
| `reward_to_go` | REINFORCE | return after the action |
| `full_return` | REINFORCE in its simplest form | return of the whole episode, the same for every action |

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
# Vanilla Policy Gradient, about 13 minutes on one CPU core
uv run python src/vanilla-policy-gradient/01_vanilla_policy_gradient.py

# REINFORCE, about 34 minutes
uv run python src/vanilla-policy-gradient/01_vanilla_policy_gradient.py --action-score reward_to_go
```

`--seed` sets another random seed. The networks are small, so a CPU is enough. The script writes the training plot into this folder and the trained policy into `training_output_lunar_lander/discrete/`.

Watch the trained policies land:

```Bash
uv run python src/run-lunar-lander/LunarLander_in_Action_ONNX.py training_output_lunar_lander/discrete/vanilla_policy_gradient_lunar_lander/trained_vpg_2026-12-25_21-29.onnx
uv run python src/run-lunar-lander/LunarLander_in_Action_ONNX.py training_output_lunar_lander/discrete/reinforce_lunar_lander/trained_reinforce_2026-12-25_22-28.onnx
```

## 📊 Results

Mean reward of the final policy over 100 episodes that training never saw, always taking the most likely action. Lunar Lander counts as solved at 200.

| Algorithm | Seed 42 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Steps per update | Training steps |
|---|---|---|---|---|---|---|---|---|
| VPG | 267.6 | 264.4 | 252.0 | 270.9 | 269.0 | - | 4,000 | 3 million |
| REINFORCE | 266.2 | 238.2 | 268.9 | 239.0 | 261.7 | 185.2 | 16,000 | 8 million |
| Full return | -90.6 | - | - | - | - | - | 16,000 | 8 million |

The settings were chosen on seeds 42, 1 and 2. The other seeds only check them: REINFORCE misses 200 on one of its six seeds, VPG on none of its five.

What the tuning showed:

- **Policy learning rate**: with Spinning Up's 3e-4, 3 million steps only taught the VPG lander to hover until time ran out (-58.4, -72.7 and -48.5). The script uses 3e-3. At 1e-2 and half the training steps, one of three seeds failed after its reward had collapsed.
- **Batch size for REINFORCE**: with VPG's settings, REINFORCE failed on all three seeds (-26.5, -38.5 and 103.0). Training for 8 million steps did not help on its own (106.6, 137.4 and -37.5). Only batches four times as large did.
- **Full return**: scoring every action with the return of the whole episode never learned to land.

![Vanilla Policy Gradient training](vanilla_policy_gradient_training_results.png)

![REINFORCE training](reinforce_training_results.png)

## 📝 Notes

-   Make sure `swig` is installed before installing Box2D dependencies.    
-   Box2D environments may require additional system libraries depending on your OS.
