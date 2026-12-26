# Lunar Lander: Trained Policies Compared

Every policy here was trained with the script or notebook of its lesson and then scored by the same program on the same 100 episodes, which no training run ever saw:

```bash
uv run python src/utils/evaluate_lunar_lander.py <policy>.onnx [--continuous]
```

The policies act without exploration. Lunar Lander counts as solved at a mean reward of 200 over 100 episodes.

## Discrete Actions (`LunarLander-v3`)

| Algorithm | Mean reward | Std | Lowest | Episodes >= 200 | Mean length | Training steps | Training time |
|---|---|---|---|---|---|---|---|
| [DQN](../src/deep-q-learning/) | 247.57 | 54.46 | 56.57 | 84% | 345 | 500 episodes | not recorded |
| [VPG](../src/vanilla-policy-gradient/) | 265.69 | 27.11 | 79.86 | 99% | 259 | 3 million | 13 min |
| [REINFORCE](../src/vanilla-policy-gradient/) | 257.63 | 50.20 | -24.46 | 96% | 278 | 8 million | 34 min |
| [A2C](../src/advantage-actor-critic/) | 267.17 | 48.13 | 28.02 | 95% | 218 | 10 million | 13 min |
| [TRPO](../src/trust-region-policy-optimization/) | 281.61 | 18.18 | 242.44 | 100% | 174 | 3 million | 9 min |
| [PPO](../src/proximal-policy-optimization/) | 276.14 | 18.17 | 234.13 | 100% | 208 | 2 million | 4 min |

## Continuous Actions (`LunarLander-v3`, `continuous=True`)

| Algorithm | Mean reward | Std | Lowest | Episodes >= 200 | Mean length | Training steps | Training time |
|---|---|---|---|---|---|---|---|
| [TD3](../src/deterministic-actor-critic/) | 261.19 | 57.04 | 25.06 | 94% | 193 | 500,000 | 192 min* |

## Notes

- Training time is the wall-clock time of one run on one core of an Intel i9-13980HX, without a GPU.
- One policy per algorithm says little about how reliable the algorithm is. The README in each algorithm's folder also lists the scores of other training seeds.
- \* Measured with nine other training runs on the same machine, which slow each other down.
