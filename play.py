"""
multi_lunar/play.py
-------------------
Run the cooperative environment with a heuristic controller,
a trained PPO model, or random actions.

    python play.py                  # 3 episodes, heuristic controller
    python play.py --trained        # use trained PPO model
    python play.py --random         # random actions (for comparison)
    python play.py --episodes 5
    python play.py --slow 0.04      # slower playback
"""

import argparse
import os
import time
import numpy as np
from env import parallel_env, N_OBSTACLES, OBSTACLE_MAX_HITS


# ── heuristic controller ─────────────────────────────────────────────────────

def heuristic_action(obs: np.ndarray) -> int:
    """
    PD controller for LunarLander with predictive obstacle avoidance.

    Observation layout (36-dim with N_OBSTACLES=5):
        [0-7]   own state:  x, y, vx, vy, angle, ang_vel, leg_l, leg_r
        [8-15]  other lander's state
        [16:]   obstacle data: [ox, oy, ovx, ovy] × N_OBSTACLES
    """
    x, y, vx, vy, angle, ang_vel, leg_l, leg_r = obs[:8]

    # ── base landing targets ─────────────────────────────────────────────
    angle_targ = x * 0.5 + vx * 1.0
    angle_targ = np.clip(angle_targ, -0.4, 0.4)
    hover_targ = 0.55 * abs(x)

    # ── obstacle avoidance (with trajectory prediction) ──────────────────
    obstacle_data = obs[16:16 + N_OBSTACLES * 4].reshape(-1, 4)
    obstacle_pos = obstacle_data[:, :2]
    obstacle_vel = obstacle_data[:, 2:]

    avoidance_radius = 0.40
    lookahead_steps  = 40

    for i in range(len(obstacle_pos)):
        opos = obstacle_pos[i]
        ovel = obstacle_vel[i]

        for t in [0, lookahead_steps]:
            predicted = opos + ovel * t
            dx = x - predicted[0]
            dy = y - predicted[1]
            dist = np.sqrt(dx * dx + dy * dy)

            if dist < avoidance_radius and dist > 0.001:
                strength = (avoidance_radius - dist) / avoidance_radius
                weight = 1.0 if t == 0 else 0.4
                angle_targ += (dx / dist) * strength * weight * 0.9
                hover_targ += (dy / dist) * strength * weight * 0.6

    angle_targ = np.clip(angle_targ, -0.8, 0.8)

    # ── PD control ───────────────────────────────────────────────────────
    angle_todo = (angle_targ - angle) * 0.5 - ang_vel * 1.0
    hover_todo = (hover_targ - y) * 0.5 - vy * 0.5

    if leg_l or leg_r:
        angle_todo = 0
        hover_todo = -vy * 0.5

    # ── action selection ─────────────────────────────────────────────────
    if hover_todo > abs(angle_todo) and hover_todo > 0.05:
        return 2
    elif angle_todo < -0.05:
        return 3
    elif angle_todo > 0.05:
        return 1
    return 0


# ── main loop ────────────────────────────────────────────────────────────────

def run(
    n_episodes: int = 3,
    slow: float = 0.02,
    use_random: bool = False,
    use_trained: bool = False,
    model_path: str = "models/coop_lander",
):
    # Load trained model if requested
    ppo_model = None
    if use_trained:
        model_file = model_path + ".zip"
        if os.path.exists(model_file):
            from stable_baselines3 import PPO
            ppo_model = PPO.load(model_path)
            print(f"✅ Loaded trained model from {model_file}")
        else:
            print(f"⚠️  Model file {model_file} not found — falling back to heuristic.")
            print(f"   Train first:  python train.py --quick")

    for ep in range(n_episodes):
        env = parallel_env(render_mode="human")
        obs, infos = env.reset(seed=ep * 42)
        total = {a: 0.0 for a in env.possible_agents}
        slingshots = 0
        step = 0

        mode = "TRAINED" if ppo_model else ("RANDOM" if use_random else "HEURISTIC")
        print(f"\n── Episode {ep + 1} ({mode}) ──────────────────────")

        while env.agents:
            if ppo_model is not None:
                actions = {}
                for agent in env.agents:
                    action, _ = ppo_model.predict(obs[agent], deterministic=True)
                    actions[agent] = int(action)
            elif use_random:
                actions = {
                    agent: env.action_space(agent).sample()
                    for agent in env.agents
                }
            else:
                actions = {
                    agent: heuristic_action(obs[agent])
                    for agent in env.agents
                }

            obs, rewards, terms, truncs, infos = env.step(actions)
            env.render()

            for agent in list(terms.keys()):
                hits = infos.get(agent, {}).get("obstacle_hits", 0)
                if terms[agent] and hits >= OBSTACLE_MAX_HITS:
                    print(f"  💥 {agent} destroyed by obstacles! ({OBSTACLE_MAX_HITS} hits)")
                if infos.get(agent, {}).get("slingshot"):
                    slingshots += 1
                    print(f"  🚀 {agent} slingshot boost!")

            for agent, r in rewards.items():
                total[agent] += r

            step += 1
            time.sleep(slow)

        print(f"Steps: {step}  |  Slingshots: {slingshots}")
        for agent, r in total.items():
            print(f"  {agent}: {r:.1f}")

        env.close()
        time.sleep(0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int,   default=3)
    parser.add_argument("--slow",     type=float, default=0.02,
                        help="Sleep seconds between steps (slow-motion)")
    parser.add_argument("--random",   action="store_true",
                        help="Use random actions instead of heuristic controller")
    parser.add_argument("--trained",  action="store_true",
                        help="Use a trained PPO model (loads from --model-path)")
    parser.add_argument("--model-path", type=str, default="models/coop_lander",
                        help="Path to saved PPO model (no .zip)")
    args = parser.parse_args()
    run(
        n_episodes=args.episodes,
        slow=args.slow,
        use_random=args.random,
        use_trained=args.trained,
        model_path=args.model_path,
    )