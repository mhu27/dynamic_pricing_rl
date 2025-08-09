import numpy as np

class LinUCBAgent:
    def __init__(self, n_actions, context_dim, alpha=1.0):
        self.n_actions = n_actions
        self.context_dim = context_dim
        self.alpha = alpha

        self.A = [np.identity(context_dim) for _ in range(n_actions)]
        self.b = [np.zeros((context_dim, 1)) for _ in range(n_actions)]  # shape (4, 1)

    def select_action(self, context):
        context = context.reshape(4, 1)  # shape: (4, 1)

        #print("DEBUG: context shape =", context.shape)  # 🔍 调试打印

        p = np.zeros(self.n_actions)

        for a in range(self.n_actions):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]  # shape: (4, 1)

            #print("DEBUG: theta shape =", theta.shape)

            mean = float(context.T @ theta)  # shape: (1, 1) → scalar
            uncertainty = self.alpha * float(np.sqrt(context.T @ A_inv @ context))
            p[a] = mean + uncertainty

        return np.argmax(p)

    def update(self, action, context, reward):
        context = context.reshape(-1, 1)  # shape: (4, 1)
        self.A[action] += context @ context.T
        self.b[action] += reward * context
