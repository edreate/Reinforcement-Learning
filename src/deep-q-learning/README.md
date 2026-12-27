# Deep Q-Learning Algorithm

This project implements the **Deep Q-Learning (DQN)** algorithm using PyTorch and Gymnasium environments (including Box2D environments such as LunarLander).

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

Launch Jupyter Notebook:

```Bash
jupyter notebook
```
Run the training and start training your agent.

### Training as a Script

`01_deep_q_learning.py` is the notebook's algorithm as a script. Run it from the repository's main folder:

```Bash
uv run python src/deep-q-learning/01_deep_q_learning.py
```

`--seed` sets another random seed. The script writes the training plot into this folder and the trained policy into `training_output_lunar_lander/discrete/`. It took 24 minutes on one CPU core, next to other runs.

The script uses an NVIDIA GPU if there is one. With this small network and batch, that hardly matters: alone on the machine, the script ran at 546 steps per second on the GPU and at 488 on one CPU core. To train on the CPU, put `CUDA_VISIBLE_DEVICES=""` in front of the command.

Watch the trained policy land:

```Bash
uv run python src/run-lunar-lander/LunarLander_in_Action_ONNX.py training_output_lunar_lander/discrete/deep_q_network_lunar_lander/trained_dqn_2026-12-26_23-02.onnx
```

## 📊 Results of the Script

Mean reward of the final policy over 100 episodes that training never saw, always taking the action with the highest Q-value. Lunar Lander counts as solved at 200.

| Settings | Seed 42 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Training steps |
|---|---|---|---|---|---|---|---|
| **This script, 1,000 episodes** | 269.4 | 237.1 | 249.0 | 253.5 | 214.2 | 219.5 | 379,000 to 531,000 |
| The notebook's 500 episodes | 170.7 | 258.6 | 244.6 | - | - | - | 235,000 to 317,000 |

The number of episodes was chosen on seeds 42, 1 and 2. Seeds 3, 4 and 5 only check it. All six pass, seeds 4 and 5 by a small margin. All other training settings are the notebook's.

What the runs showed:

- **Training length**: with 500 episodes, seed 42 stopped during a dip. Its average reward had been near 250 before, and it recovered after about 550 episodes.
- **Dips**: more episodes make a bad end less likely, but do not rule it out. The learning rate stays constant and the script keeps the last policy, not the best one. Seed 4 reached 238 to 258 in short checks of 20 episodes from 150,000 steps on, but its final policy scores 214 and is below 200 in 31 of 100 episodes.
- **Weak episodes**: early in training, the lander learns to hover until the time limit of 1,000 steps. The final policies still run into that limit in 5 to 28 of 100 episodes, most often with seed 4, and all of those episodes stay below 200. The lander is rarely in the air then: in 64 of the 74 cases it stands on the ground and keeps firing its engines again and again, so the episode does not end and the landing bonus of 100 never comes. Another 16 of the 600 episodes end in a crash.

![DQN training with the script](dqn_script_training_results.png)

## 🔁 Double DQN

Double DQN changes one thing: when the training target needs the value of the next state, the online network chooses the action and the target network gives its value, while DQN's target network does both. Choosing and scoring with the same network favours actions whose value it happens to overestimate, and the split is meant to reduce that.

```Bash
uv run python src/deep-q-learning/01_deep_q_learning.py --algorithm double_dqn
```

Everything else is DQN's, including all settings. The run took 23 minutes on one CPU core, next to other runs. Watch the trained policy land:

```Bash
uv run python src/run-lunar-lander/LunarLander_in_Action_ONNX.py training_output_lunar_lander/discrete/double_deep_q_network_lunar_lander/trained_double_dqn_2026-12-27_11-12.onnx
```

### Results next to DQN

Measured like the table above, on the same 100 episodes:

| Algorithm | Seed 42 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Average | Training steps |
|---|---|---|---|---|---|---|---|---|
| **Double DQN** | 262.7 | 250.7 | 244.5 | 245.5 | 262.7 | 265.3 | 255.2 | 382,000 to 535,000 |
| DQN | 269.4 | 237.1 | 249.0 | 253.5 | 214.2 | 219.5 | 240.5 | 379,000 to 531,000 |

- **Score**: Double DQN is better with three seeds and worse with three. Its higher average comes mainly from seeds 4 and 5, where DQN ended weakly. Six seeds are too few to call that an advantage.
- **Overestimation**: both algorithms overestimate early, by a similar amount, and neither does at the end. The table compares the highest Q-value at the start of an episode with the discounted reward the policy then really earned, averaged over the six seeds.

| Training steps | DQN: predicted | DQN: real | Double DQN: predicted | Double DQN: real |
|---|---|---|---|---|
| 50,000 | 75 | 45 | 77 | 41 |
| 100,000 | 67 | 48 | 66 | 47 |
| 200,000 | 60 | 56 | 56 | 55 |
| End | 63 | 69 | 62 | 68 |

So on Lunar Lander, with these settings, Double DQN does not show the benefit it was designed for. The target network follows the online network closely here: over the first 200,000 steps, both chose the same action in about 9 of 10 next states, and where they did not, the two targets were almost equal.

![Double DQN training](double_dqn_training_results.png)


## 📝 Notes

-   Make sure `swig` is installed before installing Box2D dependencies.    
-   Box2D environments may require additional system libraries depending on your OS.
