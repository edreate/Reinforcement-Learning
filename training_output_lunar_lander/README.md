# Lunar Lander: Trained Policies Compared

Every policy here was trained with the script or notebook of its lesson and then scored by the same program on the same 100 episodes, which no training run ever saw:

```bash
uv run python src/utils/evaluate_lunar_lander.py <policy>.onnx [--continuous]
```

The policies act without exploration. Lunar Lander counts as solved at a mean reward of 200 over 100 episodes.

## Discrete Actions (`LunarLander-v3`)

| Algorithm | Mean reward | Std | Lowest | Episodes >= 200 | Mean length | Training steps | Training time |
|---|---|---|---|---|---|---|---|
| [DQN, notebook](../src/deep-q-learning/) | 247.57 | 54.46 | 56.57 | 84% | 345 | 500 episodes | not recorded |
| [DQN, script](../src/deep-q-learning/) | 258.61 | 46.94 | 56.96 | 91% | 297 | 379,275 (1,000 episodes) | 24 min, CPU**** |
| [Double DQN](../src/deep-q-learning/) | 257.59 | 29.89 | 180.08 | 97% | 292 | 381,566 (1,000 episodes) | 23 min, CPU****** |
| [VPG](../src/vanilla-policy-gradient/) | 265.69 | 27.11 | 79.86 | 99% | 259 | 3 million | 13 min |
| [REINFORCE](../src/vanilla-policy-gradient/) | 257.63 | 50.20 | -24.46 | 96% | 278 | 8 million | 34 min |
| [A2C](../src/advantage-actor-critic/) | 267.17 | 48.13 | 28.02 | 95% | 218 | 10 million | 13 min |
| [TRPO](../src/trust-region-policy-optimization/) | 281.61 | 18.18 | 242.44 | 100% | 174 | 3 million | 9 min |
| [PPO](../src/proximal-policy-optimization/) | 276.14 | 18.17 | 234.13 | 100% | 208 | 2 million | 4 min |
| [Discrete SAC](../src/soft-actor-critic/) | 278.47 | 17.92 | 237.11 | 100% | 198 | 1 million | 190 min, GPU*** |

## Continuous Actions (`LunarLander-v3`, `continuous=True`)

| Algorithm | Mean reward | Std | Lowest | Episodes >= 200 | Mean length | Training steps | Training time |
|---|---|---|---|---|---|---|---|
| [DDPG](../src/deterministic-actor-critic/) | 229.68 | 88.99 | -269.23 | 88% | 285 | 600,000 | 163 min, CPU***** |
| [TD3](../src/deterministic-actor-critic/) | 261.19 | 57.04 | 25.06 | 94% | 193 | 500,000 | 192 min, CPU* |
| [SAC](../src/soft-actor-critic/) | 269.52 | 26.46 | 51.88 | 99% | 198 | 500,000 | 153 min, GPU** |

## Reliability

One policy per algorithm says little about how reliable the algorithm is, so every script was also trained with other random seeds. A seed passes if its final policy reaches a mean reward of 200 over another set of 100 episodes. That set was also used to choose the settings.

| Algorithm | Seeds that pass | Weakest seed |
|---|---|---|
| PPO | 6 of 6 | 279.6 |
| A2C | 6 of 6 | 267.2 |
| TD3 (continuous) | 6 of 6 | 262.5 |
| Discrete SAC | 5 of 5 | 259.8 |
| SAC (continuous) | 6 of 6 | 257.6 |
| VPG | 5 of 5 | 252.0 |
| Double DQN | 6 of 6 | 244.5 |
| TRPO | 6 of 6 | 224.6 |
| DQN, script | 6 of 6 | 214.2 |
| REINFORCE | 5 of 6 | 185.2 |
| DQN, notebook settings | 2 of 3 | 170.7 |
| DDPG (continuous) | 3 of 6 | 124.0 |

The README in each algorithm's folder lists every seed.

## Training Speed

The training times above are from the real runs, many of which shared the machine with others. For a fair comparison, each script also ran alone for one to three minutes, on the CPU and on the GPU. The minutes are the time for all training steps at that speed.

| Algorithm | Training steps | CPU, steps per second | CPU, minutes | GPU, steps per second | GPU, minutes |
|---|---|---|---|---|---|
| PPO | 2 million | 7,712 | 4 | 4,883 | 7 |
| TRPO | 3 million | 8,171 | 6 | 7,762 | 6 |
| VPG | 3 million | 6,242 | 8 | 3,246 | 15 |
| A2C | 10 million | 18,282 | 9 | 11,632 | 14 |
| REINFORCE | 8 million | 5,363 | 25 | 3,400 | 39 |
| DQN | 379,275 | 488 | 13 | 546 | 12 |
| Double DQN | 381,566 | 533 | 12 | 628 | 10 |
| TD3 | 500,000 | 90 | 92 | 333 | 25 |
| DDPG | 600,000 | 105 | 95 | 301 | 33 |
| SAC | 500,000 | 66 | 127 | 221 | 38 |
| Discrete SAC | 1 million | 44 | 381 | 264 | 63 |

Double DQN was measured in a later session. DQN, repeated in that session, reached 558 steps per second on the CPU and 677 on the GPU, so Double DQN is 4 to 7% slower, not faster. DQN's own speed differs by 14 to 24% between the two sessions.

The speeds are from early in training. The algorithms with a replay buffer (DQN, DDPG, TD3 and both versions of SAC) slow down as it fills: with 300,000 stored transitions, drawing one batch for SAC takes about 2 ms, close to half of a whole GPU step in this test. Their full runs therefore take longer than shown, up to about twice as long for the longest ones.

## Notes

- Training time is the wall-clock time of one run. Unless the table says GPU, it is on one core of an Intel i9-13980HX. GPU means an NVIDIA RTX 3000 Ada (laptop) and one core of the same processor.
- \* Measured with nine other training runs on the same machine, which slow each other down.
- \** Measured with three to six other training runs on the same GPU.
- \*** Measured with two to five other training runs on the same GPU.
- \**** Measured with two other DQN runs on the CPU and three runs of another algorithm on the GPU.
- \***** Measured with three other DDPG runs on the CPU. DDPG is the least reliable algorithm here: only three of its six training seeds reach 200.
- \****** Measured with three to six other Double DQN runs on the CPU.
