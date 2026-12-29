"""Score an exported Lunar Lander policy on 100 episodes that training never saw.

uv run python src/utils/evaluate_lunar_lander.py <policy>.onnx [--continuous]
"""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import onnxruntime as ort

SOLVED_REWARD = 200.0


def evaluate_onnx_policy(
    model_path: Path, *, continuous: bool, episodes: int, first_seed: int
) -> tuple[list[float], list[int]]:
    """Run the policy without exploration and return episode rewards and lengths."""
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    env = gym.make("LunarLander-v3", continuous=continuous)
    episode_rewards: list[float] = []
    episode_lengths: list[int] = []

    for episode in range(episodes):
        state, _ = env.reset(seed=first_seed + episode)
        episode_reward, episode_length, done = 0.0, 0, False
        while not done:
            [output] = session.run(None, {"state": state[None].astype(np.float32)})
            action = output[0] if continuous else int(output[0].argmax())
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += float(reward)
            episode_length += 1
            done = terminated or truncated
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

    env.close()
    return episode_rewards, episode_lengths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=50_000)
    arguments = parser.parse_args()

    rewards, lengths = evaluate_onnx_policy(
        arguments.model_path,
        continuous=arguments.continuous,
        episodes=arguments.episodes,
        first_seed=arguments.first_seed,
    )
    mean_reward = float(np.mean(rewards))
    print(f"Policy:              {arguments.model_path.name}")
    print(f"Mean reward:         {mean_reward:.2f} +/- {np.std(rewards):.2f}")
    print(f"Lowest / highest:    {min(rewards):.2f} / {max(rewards):.2f}")
    print(f"Episodes >= 200:     {np.mean(np.array(rewards) >= SOLVED_REWARD):.0%}")
    print(f"Mean episode length: {np.mean(lengths):.0f}")
    print(f"Solved (mean >= {SOLVED_REWARD:.0f}): {mean_reward >= SOLVED_REWARD}")
