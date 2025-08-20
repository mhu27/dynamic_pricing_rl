import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ReplayBuffer:
    def __init__(self, capacity, state_dim):
        self.capacity = capacity
        self.state_buf = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_state_buf = np.zeros((capacity, state_dim), dtype=np.float32)
        self.action_buf = np.zeros((capacity,), dtype=np.int64)
        self.reward_buf = np.zeros((capacity,), dtype=np.float32)
        self.done_buf = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(self, state,action,reward, next_state,done):
        idx = self.ptr % self.capacity
        self.state_buf[idx] = state
        self.action_buf[idx] = action
        self.reward_buf[idx] = reward
        self.next_state_buf[idx] = next_state
        self.done_buf[idx] = float(done)
        self.ptr += 1
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.state_buf[idxs]),
            torch.from_numpy(self.action_buf[idxs]),
            torch.from_numpy(self.reward_buf[idxs]),
            torch.from_numpy(self.next_state_buf[idxs]),
            torch.from_numpy(self.done_buf[idxs]),
        )

    def sample_balanced_by_season(self, batch_size, n_seasons=4):
        per = max(1, batch_size // n_seasons)
        idxs = []
        # 假定 state 的前 4 维是季节 one-hot
        seasons = np.argmax(self.state_buf[:self.size, :4], axis=1) if self.size > 0 else np.array([], dtype=int)
        for s in range(n_seasons):
            pool = np.where(seasons == s)[0]
            if len(pool) == 0:
                continue
            take = per if len(pool) >= per else len(pool)
            choice = np.random.choice(pool, size=take, replace=len(pool) < per)
            idxs.append(choice)

        if len(idxs) == 0:
            idxs = np.random.randint(0, self.size, size=batch_size)
        else:
            idxs = np.concatenate(idxs)
            if len(idxs) < batch_size:
                pad = np.random.randint(0, self.size, size=(batch_size - len(idxs)))
                idxs = np.concatenate([idxs, pad])
            idxs = idxs[:batch_size]

        return (
            torch.from_numpy(self.state_buf[idxs]),
            torch.from_numpy(self.action_buf[idxs]),
            torch.from_numpy(self.reward_buf[idxs]),
            torch.from_numpy(self.next_state_buf[idxs]),
            torch.from_numpy(self.done_buf[idxs]),
        )


class DuelingQNet(nn.Module):
    def __init__(self, state_dim, n_actions, hidden=256):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.value = nn.Linear(hidden, 1)          # V(s)
        self.adv   = nn.Linear(hidden, n_actions)  # A(s,a)

    def forward(self, x):
        f = self.feature(x)
        v = self.value(f)                  # [B,1]
        a = self.adv(f)                    # [B,nA]
        a = a - a.mean(dim=1, keepdim=True)
        return v + a                       # [B,nA]

class DQNAgent:
    def __init__(
        self,
        state_dim,
        n_actions,
        lr=1e-4,
        gamma=0.99,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_steps=30_000,
        target_sync_every=100,
        buffer_capacity=50_000,
        batch_size=64,
        device=None,
        use_double=True,
        soft_tau=0.005,
        min_replay_size=1000,
        warmup_steps = 2000
    ):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.batch_size = batch_size
        self.target_sync_every = target_sync_every

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.q = DuelingQNet(state_dim, n_actions).to(self.device)
        self.target_q = DuelingQNet(state_dim, n_actions).to(self.device)
        self.target_q.load_state_dict(self.q.state_dict())
        self.target_q.eval()

        self.optim = optim.Adam(self.q.parameters(), lr=lr, weight_decay=1e-5)
        #self.optim = torch.optim.RMSprop(self.q.parameters(), lr=lr, alpha=0.95, eps=1e-2)
        #self.loss_fn = nn.MSELoss()
        self.loss_fn = torch.nn.SmoothL1Loss()
        self.replay = ReplayBuffer(buffer_capacity, state_dim)
        self.global_step = 0
        self.use_double = use_double
        self.soft_tau = soft_tau
        self.min_replay_size = min_replay_size

        self.warmup_steps = warmup_steps

    def _soft_update(self, tau):
        with torch.no_grad():
            for tp, p in zip(self.target_q.parameters(), self.q.parameters()):
                tp.data.mul_(1 - tau).add_(tau * p.data)

    def epsilon(self):
        frac = min(1.0, self.global_step / self.eps_decay_steps)
        return self.eps_start + (self.eps_end - self.eps_start) * frac

    def select_action(self, state_np):
        self.global_step += 1

        if self.global_step <= self.warmup_steps:
            return (self.global_step - 1) % self.n_actions


        if random.random() < self.epsilon():
            return random.randrange(self.n_actions)
        with torch.no_grad():
            s = torch.from_numpy(state_np).float().unsqueeze(0).to(self.device)
            qvals = self.q(s)  # [1, n_actions]
            return int(qvals.argmax(dim=1).item())

    def push_transition(self, s, a, r, ns, done):
        self.replay.push(s, a, r, ns, done)

    def train_step(self):
        if self.replay.size < max(self.batch_size, self.min_replay_size):
            return None

        #states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)
        states, actions, rewards, next_states, dones = self.replay.sample_balanced_by_season(self.batch_size)
        states, actions = states.to(self.device), actions.to(self.device)
        rewards, next_states = rewards.to(self.device), next_states.to(self.device)
        dones = dones.to(self.device)

        qvals = self.q(states).gather(1, actions.view(-1, 1)).squeeze(1)

        with torch.no_grad():
            if self.use_double:
                next_actions = self.q(next_states).argmax(1, keepdim=True)  # online 选动作
                next_q = self.target_q(next_states).gather(1, next_actions).squeeze(1)  # target 估值
            else:
                next_q = self.target_q(next_states).max(1)[0]
            target = rewards + self.gamma * next_q * (1.0 - dones)

        loss = self.loss_fn(qvals, target)
        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), max_norm=5.0)
        self.optim.step()

        # 用软更新（更稳），若你想保留硬同步则把下面一行换回原逻辑
        if self.soft_tau is not None:
            self._soft_update(self.soft_tau)
        elif self.global_step % self.target_sync_every == 0:
            self.target_q.load_state_dict(self.q.state_dict())

        return float(loss.item())












