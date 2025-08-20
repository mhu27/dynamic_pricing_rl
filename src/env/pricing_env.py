import gym
from gym import spaces
import numpy as np

class PricingEnv(gym.Env):
    #A simple dynamic pricing environment with seasonality and price elasticity

    def __init__(self,max_steps=30,seed=None, noise_std=1.0,base=20.0, elasticity=1.5, seasonal_effect=None):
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
        self.noise_std = float(noise_std)

        # 新增：种子 & 噪声
        self.rng = np.random.default_rng(seed)
        self.noise_std = float(noise_std)

        # 新增：显式参数
        self.base = float(base)
        self.elasticity = float(elasticity)
        if seasonal_effect is None:
            seasonal_effect = [5, 10, -3, 0]
        self.seasonal_effect = np.asarray(seasonal_effect, dtype=np.float32)
        assert self.seasonal_effect.shape == (4,), "seasonal_effect must have 4 values."

        # 环境内部状态
        self.season = 0
        self.step_count = 0


    def reset(self,seed=None, season=None):
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        if season is None:
            self.season = int(self.rng.choice([0, 1, 2, 3]))
        else:
            self.season = int(season)

        self.step_count = 0
        return np.array([self.season], dtype=np.int32)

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

        noise = float(self.rng.normal(0.0, self.noise_std)) if self.noise_std > 0 else 0.0
        return self.base - self.elasticity * price + float(self.seasonal_effect[season]) + noise
        return max(demand, 0)