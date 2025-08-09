import numpy as np

class ThompsonSamplingAgent:
    def __init__(self, n_actions,prior_mean=0.0,prior_variance=1.0):
        """
            Thompson Sampling for multi-armed bandit (no context).

            Args:
                n_actions (int): number of available actions (e.g., pricing options)
                prior_mean (float): initial mean for each action
                prior_variance (float): initial variance (uncertainty)
        """
        self.n_actions = n_actions
        self.means=np.ones(n_actions)*prior_mean # mean estimate μ_a
        self.counts = np.zeros(n_actions)        #action used
        self.initial_variance = prior_variance
        self.variances = np.ones(n_actions)*prior_variance #initial variance
        print("Initial variances:", self.variances)

    def select_action(self):
        """
                Sample from posterior of each action's reward and pick the best.
        """

        for a in range(self.n_actions):
            if self.counts[a] == 0:
                return a
        sampled_rewards = [
            np.random.normal(self.means[a], np.sqrt(self.variances[a]))
            for a in range(self.n_actions)
        ]
        return int(np.argmax(sampled_rewards))

    def update(self, action, reward):
        """
        Update the mean and variance estimates for the selected action.

        """
        self.counts[action] +=1
        #update mean
        alpha = 1.0 / self.counts[action]
        self.means[action] += alpha * (reward - self.means[action])

        # update variance, smaller
        self.variances[action] = self.initial_variance / self.counts[action]
