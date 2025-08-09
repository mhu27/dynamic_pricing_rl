import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from baseline.linucb import LinUCBAgent
import matplotlib.pyplot as plt
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from env.pricing_env import PricingEnv



def to_one_hot(index, num_classes=4):
    one_hot = np.zeros(num_classes)
    one_hot[index] = 1
    return one_hot



n_actions = 10
context_dim = 4
alpha = 1.0
n_episodes = 100
max_steps = 30

env = PricingEnv(max_steps=max_steps)
agent = LinUCBAgent(n_actions=n_actions, context_dim=context_dim, alpha=alpha)

rewards_per_episode = []

for episode in range(n_episodes):
    season = env.reset()
    context = to_one_hot(season[0])
    total_reward = 0

    for step in range(max_steps):
        # warm-start
        if episode == 0 and step < n_actions:
            action = step
        else:
            action = agent.select_action(context)

        next_obs, reward, done, info = env.step(action)
        next_context = to_one_hot(next_obs[0])

        agent.update(action, context, reward)
        context = next_context
        total_reward += reward

    rewards_per_episode.append(total_reward)
    print(f"Episode {episode+1}, Total Reward: {total_reward:.2f}")

    rewards_per_episode.append(total_reward)

print("==== Summary ====")
print(f"Average Reward over {n_episodes} episodes: {np.mean(rewards_per_episode):.2f}")


plt.plot(rewards_per_episode)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("LinUCB with Warm Start: Reward per Episode")
plt.grid(True)
plt.show()
