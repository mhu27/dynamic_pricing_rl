import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
from env.pricing_env import PricingEnv
from models.dqn_agent import DQNAgent

import torch, platform

def get_device():
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        name = torch.cuda.get_device_name(idx)
        print(f"[Device] CUDA GPU: {name} (index={idx})  PyTorch={torch.__version__}  CUDA={torch.version.cuda}")
        return torch.device("cuda")
    # Apple 芯片可用 MPS
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print(f"[Device] Apple Metal (MPS) on {platform.processor()}  PyTorch={torch.__version__}")
        return torch.device("mps")
    print(f"[Device] CPU  PyTorch={torch.__version__}")
    return torch.device("cpu")

def evaluate(env, agent, episodes=5, max_steps=30, n_actions=10):
    total = 0.0
    for _ in range(episodes):
        obs = env.reset()
        season_id, last_action = int(obs[0]), 0
        for t in range(max_steps):
            s = build_state(season_id, last_action, t, n_actions, max_steps)
            with torch.no_grad():
                q = agent.q(torch.from_numpy(s).float().unsqueeze(0).to(agent.device))
                a = int(q.argmax(1).item())
            obs, r, done, _ = env.step(a)
            total += r
            season_id, last_action = int(obs[0]), a
            if done: break
    return total / episodes

def eval_action_histogram(max_steps, n_actions, agent, episodes_per_season=5, seed=123, noise_std=1.0):
    print("[inside hist] agent is None?", agent is None, "id(agent)=", id(agent))
    assert agent is not None, "agent is None — 请检查 main() 传参，以及是否有旧版函数同名覆盖"
    eval_env = PricingEnv(max_steps=max_steps, seed=seed, noise_std=noise_std)
    prices = eval_env.price.copy()
    hist = np.zeros((4, n_actions), dtype=np.int32)
    first5 = {0: [], 1: [], 2: [], 3: []}

    for season in [0, 1, 2, 3]:
        for ep in range(episodes_per_season):
            obs = eval_env.reset(season=season)
            season_id = int(obs[0]); last_action = 0
            for t in range(max_steps):
                s = build_state(season_id, last_action, t, n_actions, max_steps)
                with torch.no_grad():
                    q = agent.q(torch.from_numpy(s).float().unsqueeze(0).to(agent.device))
                    a = int(q.argmax(1).item())
                if ep == 0 and t < 5:
                    first5[season].append(a)
                hist[season_id, a] += 1
                obs, r, done, _ = eval_env.step(a)
                season_id, last_action = int(obs[0]), a
                if done: break

    print("\n[check] first 5 greedy actions by season:", {k: v for k, v in first5.items()})
    return hist, prices




def discrete_upper_bound(env_prices, base, elasticity, seasonal_effect):
    best_per_season = []
    for se in seasonal_effect:
        vals = []
        for p in env_prices:
            d = base - elasticity * p + se
            vals.append(p * max(d, 0.0))
        best_per_season.append(max(vals))
    return 30.0 * float(np.mean(best_per_season)), best_per_season



def debug_q_by_season(agent, n_actions, max_steps):
    """
    打印每个季节在 t=0、last_action=0 的 Q 值 Top-3 动作。
    """
    for s in [0, 1, 2, 3]:
        x = build_state(s, 0, 0, n_actions, max_steps)
        with torch.no_grad():
            q = agent.q(torch.from_numpy(x).float().unsqueeze(0).to(agent.device)) \
                     .cpu().numpy().ravel()
        top = np.argsort(-q)[:3]
        print(f"Season {s}: top {top.tolist()}  q={q[top].round(2).tolist()}")


def probe_q_map(agent, n_actions, max_steps, season):
    """
    观察同一季节在不同 t / last_action 下 greedy 动作是否稳定。
    """
    print(f"\n[probe] Season {season}")
    for t in [0, 10, 20, 29]:
        best = []
        for la in [0, n_actions//2, n_actions-1]:
            x = build_state(season, la, t, n_actions, max_steps)
            with torch.no_grad():
                q = agent.q(torch.from_numpy(x).float().unsqueeze(0).to(agent.device)) \
                         .cpu().numpy().ravel()
            best.append(int(q.argmax()))
        print(f"t={t:2d}  best_by_last_action={best}")

def season_rule_policy(state_np, prices):
    # state 的前4维是季节 one-hot（若你仍是6维，也没关系，只取前4维）
    s = int(np.argmax(state_np[:4]))
    # 连续最优 p*=(20+se)/3 → 映射到最近的离散价
    seasonal_effect = [5.0, 10.0, -3.0, 0.0]
    p_star = (20.0 + seasonal_effect[s]) / 3.0
    return int(np.argmin(np.abs(prices - p_star)))
def season_one_hot(season_id: int, n=4):
    v = np.zeros(n, dtype=np.float32)
    v[season_id] = 1.0
    return v  # shape (4,)

def build_state(season_id, *_):
    v = np.zeros(4, dtype=np.float32)
    v[season_id] = 1.0
    return v  # shape (4,)


def evaluate_balanced(max_steps, n_actions, agent,
                      episodes_per_season=5, seed=123, noise_std=1.0,
                      return_per_season=False):
    eval_env = PricingEnv(max_steps=max_steps, seed=seed, noise_std=noise_std,
                      base=20.0, elasticity=1.5, seasonal_effect=[5,10,-3,0])
    returns = []
    per_season = {0: [], 1: [], 2: [], 3: []}

    for season in [0, 1, 2, 3]:
        for _ in range(episodes_per_season):
            obs = eval_env.reset(season=season)   # 固定季节
            season_id = int(obs[0]); last_action = 0; total = 0.0
            for t in range(max_steps):
                s = build_state(season_id, last_action, t, n_actions, max_steps)
                with torch.no_grad():
                    q = agent.q(torch.from_numpy(s).float().unsqueeze(0).to(agent.device))
                    a = int(q.argmax(1).item())   # 评估时 ε=0
                obs, r, done, _ = eval_env.step(a)
                total += r
                season_id, last_action = int(obs[0]), a
                if done: break
            returns.append(total)
            per_season[season].append(total)

    returns = np.array(returns, dtype=np.float32)
    mean = float(returns.mean())
    std  = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    ci   = (mean - 1.96 * std / np.sqrt(max(1, len(returns))),
            mean + 1.96 * std / np.sqrt(max(1, len(returns))))

    if return_per_season:
        per_season_mean = {k: float(np.mean(v)) for k, v in per_season.items()}
        return mean, ci, per_season_mean
    return mean, ci

def main():
    device = get_device()
    # ====== 训练配置 ======
    n_episodes = 300
    max_steps = 30
    lr = 5e-6
    gamma = 0.99
    eps_start, eps_end, eps_decay_steps = 1.0, 0.05, 10000
    target_sync_every = None
    buffer_capacity = 50_000
    batch_size = 128
    print_every = 10
    soft_tau = 0.005

    env = PricingEnv(max_steps=max_steps, base=20.0, elasticity=1.5, seasonal_effect=[5,10,-3,0], noise_std=0.2)
    n_actions = env.action_space.n
    state_dim = 4

    agent = DQNAgent(
        state_dim=state_dim,
        n_actions=n_actions,
        lr=lr,
        gamma=gamma,
        eps_start=eps_start,
        eps_end=eps_end,
        eps_decay_steps=eps_decay_steps,
        target_sync_every=target_sync_every,  # None
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
        device=device,
        soft_tau=soft_tau
    )

    ep_rewards = []
    losses = []
    eval_eps = []  # 评估发生在哪些 episode
    eval_scores = []  # 对应的评估分数（eval_reward）
    quick_eval_eps, quick_eval_scores = [], []  # 快速评估（复用原 evaluate）
    bal_eval_eps, bal_eval_scores = [], []  # 均衡评估（evaluate_balanced）
    torch.backends.cudnn.benchmark = True

    # ---- Warm-up：四季轮换 + 随机动作，先灌入经验池 ----
    warm_steps = 1000
    for i in range(warm_steps):
        s = i % 4
        obs = env.reset(season=s)
        season_id = int(obs[0]);
        last_action = 0
        for t in range(max_steps):
            state = build_state(season_id, last_action, t, n_actions, max_steps)
            action = np.random.randint(n_actions)
            next_obs, reward, done, _ = env.step(action)
            next_season_id = int(next_obs[0])
            next_state = build_state(next_season_id, action, t + 1, n_actions, max_steps)
            agent.push_transition(state, action, reward, next_state, done)
            season_id, last_action = next_season_id, action
            if done: break

    for ep in range(1, n_episodes + 1):
        obs = env.reset()               # obs = [season_id]
        season_id = int(obs[0])
        last_action = 0                 # 初始上次动作：给 0
        total_reward = 0.0

        for t in range(max_steps):
            state = build_state(season_id, last_action, t, n_actions, max_steps)
            action = agent.select_action(state)

            next_obs, reward, done, info = env.step(action)
            next_season_id = int(next_obs[0])

            next_state = build_state(next_season_id, action, t + 1, n_actions, max_steps)
            agent.push_transition(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)

            total_reward += reward
            season_id = next_season_id
            last_action = action

            if done:
                break

        ep_rewards.append(total_reward)

        if ep % print_every == 0:
            avg = np.mean(ep_rewards[-print_every:])


            q_eval = evaluate(env, agent, episodes=5, max_steps=max_steps, n_actions=n_actions)
            quick_eval_eps.append(ep);
            quick_eval_scores.append(float(q_eval))

            # 均衡评估（推荐：四季×N次，波动小）
            bal_mean, (lo, hi) = evaluate_balanced(max_steps, n_actions, agent,
                                                   episodes_per_season=5, seed=123 + ep)
            bal_eval_eps.append(ep);
            bal_eval_scores.append(float(bal_mean))

            print(
                f"Episode {ep:4d} | Last {print_every:2d} avg reward: {avg:.2f} | "
                f"epsilon={agent.epsilon():.3f} | buffer={agent.replay.size} | "
                f"avg loss={np.mean(losses[-(print_every * max_steps):]) if losses else float('nan'):.2f} | "
                f"quick_eval={q_eval:.1f} | balanced_eval={bal_mean:.1f} 95%CI[{lo:.0f},{hi:.0f}]"
            )
    print("\n=== Balanced eval (noisy vs. no-noise) ===")
    # 有噪声评估
    mean1, ci1, per1 = evaluate_balanced(
        max_steps, n_actions, agent,
        episodes_per_season=20, seed=999, noise_std=1.0, return_per_season=True
    )
    print(f"[balanced noisy ] mean={mean1:.1f} 95%CI[{ci1[0]:.0f},{ci1[1]:.0f}] per-season={per1}")

    # 无噪声评估（上限参考）
    mean0, ci0, per0 = evaluate_balanced(
        max_steps, n_actions, agent,
        episodes_per_season=20, seed=999, noise_std=0.0, return_per_season=True
    )
    print(f"[balanced no-noise] mean={mean0:.1f} 95%CI[{ci0[0]:.0f},{ci0[1]:.0f}] per-season={per0}")

    # Q 值探针（看是否真的“用到了季节”）
    print("\n=== Q by season (greedy, top-3) ===")
    debug_q_by_season(agent, n_actions, max_steps)

    for s in [0, 1, 2, 3]:
        probe_q_map(agent, n_actions, max_steps, season=s)

    print("[caller] agent is None?", agent is None, "id(agent)=", id(agent))
    hist, prices = eval_action_histogram(
        max_steps=max_steps, n_actions=n_actions, agent=agent,
        episodes_per_season=10, seed=42, noise_std=1.0
    )

    season_names = ["Spring(0)", "Summer(1)", "Autumn(2)", "Winter(3)"]
    print("\n=== Eval action histogram (counts per season × action) ===")
    for s in range(4):
        top_idx = int(hist[s].argmax())
        print(f"{season_names[s]:>10}: top_action={top_idx} (price={prices[top_idx]:.0f}), "
              f"count={hist[s, top_idx]}, row={hist[s].tolist()}")
    print("\n==== Training finished ====")
    print(f"Average reward over last 50 episodes: {np.mean(ep_rewards[-50:]):.2f}")

    print("\n=== Q by season (greedy, top-3) ===")
    debug_q_by_season(agent, n_actions, max_steps)

    # 训练结束后：
    ub_total, ub_per_season = discrete_upper_bound(
        env.price, base=env.base, elasticity=env.elasticity, seasonal_effect=env.seasonal_effect
    )
    print(f"[theoretical discrete UB] total≈{ub_total:.1f} per_season×30={[round(30 * x, 1) for x in ub_per_season]}")

    return ep_rewards, losses, quick_eval_eps, quick_eval_scores, bal_eval_eps, bal_eval_scores




if __name__ == "__main__":
    ep_rewards, losses, q_eps, q_scores, b_eps, b_scores = main()

    import matplotlib.pyplot as plt, pandas as pd


    reward_series = pd.Series(ep_rewards, dtype="float32").rolling(window=10).mean()
    loss_series = pd.Series(losses, dtype="float32").rolling(window=200).mean()

    plt.figure(figsize=(13, 5))
    plt.subplot(1, 2, 1)
    plt.plot(reward_series, label="Train reward (10-ep avg)")
    if q_eps: plt.plot(q_eps, q_scores, marker=".", linewidth=1, label="Eval quick (ε=0)")
    if b_eps: plt.plot(b_eps, b_scores, marker="o", linewidth=1, label="Eval balanced (ε=0)")
    plt.title("Reward vs Eval")
    plt.xlabel("Episode");
    plt.ylabel("Reward");
    plt.grid(True);
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(loss_series)
    plt.title("Loss (rolling avg)");
    plt.xlabel("Training Step");
    plt.ylabel("Loss");
    plt.grid(True)
    plt.tight_layout();
    plt.show()
