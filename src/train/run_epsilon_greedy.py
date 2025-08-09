import sys
import os
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

from env.pricing_env import PricingEnv
from baseline.epsilon_greedy import EpsilonGreedyAgent

#set parameter
n_episodes=100
epsilon=0.1

env = PricingEnv()
n_actions = env.action_space.n

agent= EpsilonGreedyAgent(n_actions=n_actions, epsilon=epsilon)

episode_rewards = []

for episode in range(n_episodes):
    obs = env.reset()
    total_reward = 0

    done = False
    while not done:
        action = agent.select_action()
        obs, reward, done, info = env.step(action)
        agent.update(action, reward)
        total_reward += reward

    episode_rewards.append(total_reward)
    print(f"Episode {episode+1:3d}: Total Reward = {total_reward:.2f}")

print("\n==== Summary ====")
print(f"Average Reward over {n_episodes} episodes: {np.mean(episode_rewards):.2f}")

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.plot(episode_rewards, label='Episode Reward')
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.title(f'Epsilon-Greedy (ε={epsilon}) Performance over {n_episodes} Episodes')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()