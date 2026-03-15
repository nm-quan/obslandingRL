"""
multi_lunar/train.py
--------------------
Train two cooperative landers using Independent PPO —
each agent runs its own PPO policy but observes the other agent's state,
obstacle positions/velocities, and learns to avoid or slingshot off obstacles.

Requirements
------------
    pip install gymnasium[box2d] pettingzoo stable-baselines3 supersuit

Usage
-----
    # Full training (2M steps)
    python train.py

    # Quick smoke test (500K steps)
    python train.py --quick

    # Curriculum training (no obstacles → some → full)
    python train.py --curriculum

    # Evaluate a saved model visually
    python train.py --eval --load models/coop_lander
"""

import argparse
import os

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor
from supersuit import (
    black_death_v3,
    pettingzoo_env_to_vec_env_v1,
    concat_vec_envs_v1,
)

import env as env_module
from env import parallel_env


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_vec_env(n_envs: int = 8, render_mode=None):
    """
    Convert the PettingZoo parallel env into a vectorised SB3 env.

    SuperSuit's pettingzoo_env_to_vec_env stacks both agents as separate
    "workers", so a model with Discrete(4) actions and the combined obs
    naturally trains on data from both landers simultaneously.
    """
    def _make():
        return parallel_env(render_mode=render_mode)

    # Each parallel env contributes 2 sub-envs (one per agent)
    # black_death: dead agents get zero obs/rewards (needed for 3-strike game over)
    raw = black_death_v3(_make())
    vec = pettingzoo_env_to_vec_env_v1(raw)
    vec = concat_vec_envs_v1(vec, n_envs // 2, num_cpus=1, base_class="stable_baselines3")
    vec = VecMonitor(vec)
    return vec


# ─────────────────────────────────────────────────────────────────────────────
# Train
# ─────────────────────────────────────────────────────────────────────────────

def train(
    total_steps: int = 2_000_000,
    save_path: str = "models/coop_lander",
    curriculum: bool = False,
):
    print("=" * 60)
    print("  Cooperative LunarLander — Independent PPO")
    print("=" * 60)
    print(f"  Total steps  : {total_steps:,}")
    print(f"  Save path    : {save_path}")
    print(f"  Curriculum   : {curriculum}")
    print()

    vec_env = make_vec_env(n_envs=8)

    model = PPO(
        policy          = "MlpPolicy",
        env             = vec_env,
        learning_rate   = 3e-4,
        n_steps         = 2048,         # longer rollouts for better credit assignment
        batch_size      = 256,
        n_epochs        = 10,
        gamma           = 0.99,
        gae_lambda      = 0.95,
        clip_range      = 0.2,
        ent_coef        = 0.02,         # extra entropy for exploration (slingshots)
        vf_coef         = 0.5,
        max_grad_norm   = 0.5,
        verbose         = 1,
        tensorboard_log = "logs/",
        policy_kwargs   = dict(
            net_arch = [256, 256],       # larger network for 36-dim obs
        ),
    )

    if curriculum:
        # ── Phase 1: learn basic landing (no obstacles) ──────────────────
        phase1_steps = int(total_steps * 0.4)
        phase2_steps = int(total_steps * 0.3)
        phase3_steps = total_steps - phase1_steps - phase2_steps

        print(f"\n🎓 Curriculum Phase 1/3: Basic landing (no obstacles)")
        print(f"   {phase1_steps:,} steps with N_OBSTACLES=0")
        original_n = env_module.N_OBSTACLES
        env_module.N_OBSTACLES = 0
        vec_env_p1 = make_vec_env(n_envs=8)
        model.set_env(vec_env_p1)
        model.learn(total_timesteps=phase1_steps, progress_bar=True, reset_num_timesteps=True)
        vec_env_p1.close()

        # ── Phase 2: learn avoidance (fewer obstacles) ───────────────────
        print(f"\n🎓 Curriculum Phase 2/3: Avoidance ({3} obstacles)")
        print(f"   {phase2_steps:,} steps with N_OBSTACLES=3")
        env_module.N_OBSTACLES = 3
        vec_env_p2 = make_vec_env(n_envs=8)
        model.set_env(vec_env_p2)
        model.learn(total_timesteps=phase2_steps, progress_bar=True, reset_num_timesteps=False)
        vec_env_p2.close()

        # ── Phase 3: full environment (slingshot discovery) ──────────────
        print(f"\n🎓 Curriculum Phase 3/3: Full environment ({original_n} obstacles)")
        print(f"   {phase3_steps:,} steps with N_OBSTACLES={original_n}")
        env_module.N_OBSTACLES = original_n
        vec_env_p3 = make_vec_env(n_envs=8)
        model.set_env(vec_env_p3)
        model.learn(total_timesteps=phase3_steps, progress_bar=True, reset_num_timesteps=False)
        vec_env_p3.close()
    else:
        # ── Standard training ────────────────────────────────────────────
        model.learn(
            total_timesteps     = total_steps,
            progress_bar        = True,
            reset_num_timesteps = True,
        )
        vec_env.close()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"\n✅ Model saved to {save_path}.zip")


# ─────────────────────────────────────────────────────────────────────────────
# Evaluate
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(load_path: str = "models/coop_lander", n_episodes: int = 10):
    print(f"Loading model from {load_path}.zip …")
    model = PPO.load(load_path)

    episode_rewards = []

    for ep in range(n_episodes):
        raw_env = parallel_env(render_mode="human")
        obs, _ = raw_env.reset(seed=ep)
        total_reward = {a: 0.0 for a in raw_env.agents}
        slingshots = 0

        while raw_env.agents:
            actions = {}
            for agent in raw_env.agents:
                action, _ = model.predict(obs[agent], deterministic=True)
                actions[agent] = int(action)

            obs, rewards, terms, truncs, infos = raw_env.step(actions)
            raw_env.render()

            for agent, r in rewards.items():
                total_reward[agent] += r
            for agent, info in infos.items():
                if info.get("slingshot"):
                    slingshots += 1

        ep_total = sum(total_reward.values())
        episode_rewards.append(ep_total)
        print(f"  Episode {ep+1:2d}: total reward = {ep_total:8.1f}  "
              f"slingshots = {slingshots}  "
              f"| per agent: { {a: f'{v:.1f}' for a, v in total_reward.items()} }")
        raw_env.close()

    print(f"\nMean total reward over {n_episodes} episodes: {np.mean(episode_rewards):.1f}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cooperative LunarLander MARL")
    parser.add_argument("--steps",      type=int,  default=2_000_000,           help="Training steps")
    parser.add_argument("--save",       type=str,  default="models/coop_lander", help="Save path (no .zip)")
    parser.add_argument("--load",       type=str,  default="models/coop_lander", help="Load path for eval")
    parser.add_argument("--eval",       action="store_true",                     help="Run evaluation")
    parser.add_argument("--episodes",   type=int,  default=10,                   help="Eval episodes")
    parser.add_argument("--quick",      action="store_true",                     help="Quick 500K step run")
    parser.add_argument("--curriculum", action="store_true",                     help="3-phase curriculum")
    args = parser.parse_args()

    if args.eval:
        evaluate(load_path=args.load, n_episodes=args.episodes)
    else:
        steps = 500_000 if args.quick else args.steps
        train(total_steps=steps, save_path=args.save, curriculum=args.curriculum)