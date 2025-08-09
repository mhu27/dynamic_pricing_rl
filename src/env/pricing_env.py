import gym
from gym import spaces
import numpy as np

class PricingEnv(gym.Env):
    #A simple dynamic pricing environment with seasonality and price elasticity

    def __init__(self,max_steps=30):
        super(PricingEnv,self).__init__()

        # Assume price range: 5$-14$
        self.price = np.linspace(5,14,10)
        self.n_price=len(self.price)
        self.action_space = spaces.Discrete(self.n_price)

        #Observation space：one dimension, season indicator (0 = speing, 1 = summer, .....)
        self.observation_space = spaces.Box(low=0 ,high=3, shape=(1,), dtype=np.int32)

        self.season = 0
        self.step_count = 0
        self.max_steps=max_steps

    def reset(self):
        self.season = np.random.choice([0,1,2,3])
        self.step_count=0
        return np.array([self.season],self.season)

    def step(self, action):
        price  = self.price[action]
        demand = self._simulate_demand(price,self.season)

        reward = price * demand
        self.step_count +=1
        done = self.step_count >= self.max_steps

        obs = np.array([self.season],dtype=np.int32)
        info = {"price":price, "demand":demand}
        return obs, reward, done, info

    def _simulate_demand(self, price, season):
        #demand=base-elasticity*price+seasonal_effect + noise

        base = 20
        elasticity = 1.5
        seasonal_effect = [5,10,-3,0]
        noise = np.random.normal(0,1)

        demand = base - elasticity*price+seasonal_effect[season]+noise
        return max(demand, 0)