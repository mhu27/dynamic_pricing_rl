import sys
import os
import numpy as np
import matplotlib.pyplot as plt


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

from env.pricing_env import PricingEnv
from baseline.thompson_sampling import ThompsonSamplingAgent

#parameter
n_episodes = 100
env = PricingEnv()
n_actions = env.action_space.n

agent = ThompsonSamplingAgent(n_actions=n_actions, prior_mean=0.0, prior_variance=50.0)
episode_rewards = []
action_counts = np.zeros(n_actions)

# main loop
for episode in range(n_episodes):
    obs = env.reset()
    total_reward = 0
    done = False
    step_in_episode = 0

    while not done:
        action = agent.select_action()
        obs, reward, done, info = env.step(action)
        agent.update(action, reward)
        action_counts[action] += 1
        total_reward += reward

        print(f"Episode {episode+1:3d}, Step {step_in_episode+1:2d}: "
              f"Action={action}, Reward={reward:.2f}, "
              f"Mean={agent.means[action]:.2f}, Var={agent.variances[action]:.4f}")

        step_in_episode += 1
    episode_rewards.append(total_reward)

print("\n==== Summary ====")
print(f"Average Reward over {n_episodes} episodes: {np.mean(episode_rewards):.2f}")


plt.figure(figsize=(12, 5))
plt.plot(episode_rewards, label='Episode Reward')
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.title('Thompson Sampling: Total Reward per Episode')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


plt.figure(figsize=(10, 4))
plt.bar(np.arange(n_actions), action_counts)
plt.xlabel('Action (Price Index)')
plt.ylabel('Times Selected')
plt.title('Thompson Sampling: Action Selection Frequency')
plt.tight_layout()
plt.show()



