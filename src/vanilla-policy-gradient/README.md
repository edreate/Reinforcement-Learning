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
uv run python src/vanilla-policy-gradient/01_vanilla_policy_gradient.py
```

`--seed` sets another random seed. The networks are small, so a CPU is enough. The script writes the training plot into this folder and the trained policy into `training_output_lunar_lander/discrete/`.

Watch the trained policy land:

```Bash
uv run python src/run-lunar-lander/LunarLander_in_Action_ONNX.py training_output_lunar_lander/discrete/vanilla_policy_gradient_lunar_lander/trained_vpg_2026-12-25_21-29.onnx
```

## 📊 Results

Mean reward of the final policy over 100 episodes that training never saw, always taking the most likely action. Lunar Lander counts as solved at 200.

| Algorithm | Seed 42 | Seed 1 | Seed 2 | Training steps |
|---|---|---|---|---|
| VPG | 267.6 | 264.4 | 252.0 | 3 million |

With Spinning Up's policy learning rate of 3e-4, the same 3 million steps only taught the lander to hover until time ran out (-58.4, -72.7 and -48.5). The script uses 3e-3. At 1e-2 it learned faster, but the reward collapsed again and again, and one of three seeds failed.

![Vanilla Policy Gradient training](vanilla_policy_gradient_training_results.png)

## 📝 Notes

-   Make sure `swig` is installed before installing Box2D dependencies.    
-   Box2D environments may require additional system libraries depending on your OS.
