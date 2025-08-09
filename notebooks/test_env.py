from src.env.pricing_env import PricingEnv

env=PricingEnv()

obs = env.reset()
done = False
total_reward = 0

while not done:
    action = env.action_space.sample()
    obs, reward, done, info=env.step(action)
    total_reward += reward
    print(f"Action: {action}, Price: {info['price']:.2f}, Demand: {info['demand']:.2f}, Reward: {reward:.2f}")

print(f"Total reward: {total_reward:.2f}")