"""
multi_lunar/env.py
------------------
Cooperative two-lander PettingZoo environment built on top of
Gymnasium's LunarLander-v3 (Box2D).

Two landers share a single world.  A shared bonus is added when
*both* agents land successfully in the same episode, encouraging
emergent coordination (they must avoid mid-air collisions and
conserve fuel so that both reach the pad).

Moving space obstacles drift through the flight path.  They have
physical boundaries that push landers on contact.  Each hit is
counted — after OBSTACLE_MAX_HITS the agent is terminated.

Observation space (per agent):
    own 8  [x, y, vx, vy, angle, ang_vel, leg_l, leg_r]
  + other 8
  + N_OBSTACLES × 4 [ox, oy, ovx, ovy]  (obstacle pos + vel)
  = 16 + N_OBSTACLES*4  (default 36)

Action space (per agent): Discrete(4) — same as LunarLander-v3
    0 = do nothing
    1 = fire left orientation engine
    2 = fire main engine
    3 = fire right orientation engine
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium.utils import EzPickle
from pettingzoo import ParallelEnv
from pettingzoo.utils import parallel_to_aec, wrappers

# ── constants ────────────────────────────────────────────────────────────────
COOPERATIVE_BONUS   = 100.0   # extra reward split between agents when both land
COLLISION_PENALTY   = -50.0   # penalty if the two landers collide mid-air
COLLISION_DIST      = 0.25    # normalised distance threshold for "collision"
MAX_STEPS           = 1000

# ── obstacle constants ───────────────────────────────────────────────────────
N_OBSTACLES            = 5       # number of random space obstacles per episode
OBSTACLE_PENALTY       = -30.0   # penalty when a lander FIRST touches an obstacle
OBSTACLE_DIST          = 0.12    # normalised distance threshold for obstacle hit
OBSTACLE_MAX_HITS      = 3       # game over after this many hits
OBSTACLE_PUSH_STRENGTH = 3.0     # Box2D velocity impulse on contact (m/s)
OBSTACLE_SPEED_MIN     = 0.002   # min obstacle drift speed per step (normalised)
OBSTACLE_SPEED_MAX     = 0.006   # max obstacle drift speed per step (normalised)

# ── reward-shaping constants ─────────────────────────────────────────────────
SLINGSHOT_BONUS        = 15.0    # bonus when obstacle push moves lander toward pad
PROXIMITY_DANGER_DIST  = 0.30    # proximity warning radius (> OBSTACLE_DIST)
PROXIMITY_DANGER_COST  = -0.5    # per-step cost when inside warning zone
APPROACH_SHAPING       = 0.1     # reward per unit reduction in |x| toward pad

# Obstacle movement boundaries (normalised coords)
_OBS_X_MIN, _OBS_X_MAX = -0.55, 0.55
_OBS_Y_MIN, _OBS_Y_MAX =  0.08, 0.90

# Gymnasium LunarLander internal rendering constants
_VIEWPORT_W = 600
_VIEWPORT_H = 400
_SCALE      = 30.0
_LEG_DOWN   = 18


def env(**kwargs):
    """Wrap in AEC + standard PettingZoo wrappers (for SB3 / eval)."""
    raw = CoopLunarLanderEnv(**kwargs)
    raw = parallel_to_aec(raw)
    raw = wrappers.AssertOutOfBoundsWrapper(raw)
    raw = wrappers.OrderEnforcingWrapper(raw)
    return raw


def parallel_env(**kwargs):
    return CoopLunarLanderEnv(**kwargs)


# ── main environment ──────────────────────────────────────────────────────────
class CoopLunarLanderEnv(ParallelEnv, EzPickle):
    """
    Parallel PettingZoo environment — both agents step simultaneously.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "coop_lunar_lander_v0",
    }

    def __init__(self, render_mode: str | None = None):
        EzPickle.__init__(self, render_mode=render_mode)
        self.render_mode  = render_mode
        self.possible_agents = ["lander_0", "lander_1"]

        # We keep two independent Gymnasium LunarLander envs that share the
        # same random seed so terrain / pad are identical.
        self._envs: dict[str, gym.Env] = {}
        self._seed = None

        # Spaces — obs = own 8 + other 8 + obstacle (pos+vel), Discrete(4) action
        self._obs_dim = 16 + N_OBSTACLES * 4
        single_obs = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._obs_dim,), dtype=np.float32
        )
        single_act = gym.spaces.Discrete(4)

        self.observation_spaces = {a: single_obs for a in self.possible_agents}
        self.action_spaces      = {a: single_act for a in self.possible_agents}

    # ── PettingZoo API ────────────────────────────────────────────────────────

    def observation_space(self, agent: str):
        return self.observation_spaces[agent]

    def action_space(self, agent: str):
        return self.action_spaces[agent]

    def reset(self, seed: int | None = None, options: dict | None = None):
        self._seed = seed if seed is not None else np.random.randint(0, 2**31)
        self.agents = self.possible_agents[:]
        self._step_count = 0
        self._landed: dict[str, bool] = {a: False for a in self.agents}
        self._crashed: dict[str, bool] = {a: False for a in self.agents}

        self._raw_obs: dict[str, np.ndarray] = {}

        for i, agent in enumerate(self.agents):
            self._envs[agent] = gym.make(
                "LunarLander-v3",
                render_mode="rgb_array" if (i == 0 and self.render_mode is not None) else None,
            )
            obs, _ = self._envs[agent].reset(seed=self._seed + i)
            self._raw_obs[agent] = obs.astype(np.float32)

        # ── spawn moving obstacles ───────────────────────────────────────────
        rng = np.random.default_rng(self._seed)

        self._obstacle_pos = rng.uniform(
            low=[_OBS_X_MIN + 0.1, _OBS_Y_MIN + 0.05],
            high=[_OBS_X_MAX - 0.1, _OBS_Y_MAX - 0.05],
            size=(N_OBSTACLES, 2),
        ).astype(np.float32)

        # Random velocity: random direction, random speed
        angles = rng.uniform(0, 2 * np.pi, N_OBSTACLES)
        speeds = rng.uniform(OBSTACLE_SPEED_MIN, OBSTACLE_SPEED_MAX, N_OBSTACLES)
        self._obstacle_vel = np.column_stack([
            np.cos(angles) * speeds,
            np.sin(angles) * speeds,
        ]).astype(np.float32)

        # Hit tracking (per agent)
        self._obstacle_hits: dict[str, int] = {a: 0 for a in self.agents}
        self._touching: dict[str, set] = {a: set() for a in self.agents}
        self._prev_abs_x: dict[str, float] = {}

        observations = self._make_obs()
        infos = {a: {} for a in self.agents}
        return observations, infos

    def step(self, actions: dict[str, int]):
        self._step_count += 1

        rewards    = {a: 0.0 for a in self.agents}
        terminations = {a: False for a in self.agents}
        truncations  = {a: False for a in self.agents}
        infos        = {a: {} for a in self.agents}

        for agent, action in actions.items():
            if self._landed[agent] or self._crashed[agent]:
                # Agent already done — step with no-op
                obs, rew, term, trunc, info = self._envs[agent].step(0)
            else:
                obs, rew, term, trunc, info = self._envs[agent].step(action)

            self._raw_obs[agent] = np.asarray(obs, dtype=np.float32)
            rewards[agent]      += float(rew)
            terminations[agent]  = bool(term)
            truncations[agent]   = bool(trunc) or self._step_count >= MAX_STEPS
            infos[agent]         = info

            if term:
                # Gymnasium encodes a successful landing via positive terminal reward
                if rew >= 90:          # heuristic: landing bonus ≥ 100 pts
                    self._landed[agent]  = True
                else:
                    self._crashed[agent] = True

        # ── cooperative bonus ────────────────────────────────────────────────
        if all(self._landed[a] for a in self.agents):
            for a in self.agents:
                rewards[a] += COOPERATIVE_BONUS / len(self.agents)

        # ── collision penalty (only when both agents are still active) ──────
        if len(self.agents) == 2:
            pos = {a: self._raw_obs[a][:2] for a in self.agents}  # x, y
            dist = float(np.linalg.norm(pos[self.agents[0]] - pos[self.agents[1]]))
            if dist < COLLISION_DIST:
                for a in self.agents:
                    rewards[a] += COLLISION_PENALTY / len(self.agents)

        # ── move obstacles ───────────────────────────────────────────────────
        self._obstacle_pos += self._obstacle_vel

        # Bounce off boundaries
        for i in range(N_OBSTACLES):
            if self._obstacle_pos[i, 0] < _OBS_X_MIN or self._obstacle_pos[i, 0] > _OBS_X_MAX:
                self._obstacle_vel[i, 0] *= -1
                self._obstacle_pos[i, 0] = np.clip(self._obstacle_pos[i, 0], _OBS_X_MIN, _OBS_X_MAX)
            if self._obstacle_pos[i, 1] < _OBS_Y_MIN or self._obstacle_pos[i, 1] > _OBS_Y_MAX:
                self._obstacle_vel[i, 1] *= -1
                self._obstacle_pos[i, 1] = np.clip(self._obstacle_pos[i, 1], _OBS_Y_MIN, _OBS_Y_MAX)

        # ── obstacle collisions (push + slingshot + hit counter + game over) ──
        for a in self.agents:
            if terminations[a] or truncations[a]:
                continue  # already done this step

            agent_pos = self._raw_obs[a][:2]
            agent_x = float(agent_pos[0])
            currently_touching: set[int] = set()

            for idx in range(N_OBSTACLES):
                obs_pos = self._obstacle_pos[idx]
                diff = agent_pos - obs_pos
                dist = float(np.linalg.norm(diff))

                if dist < OBSTACLE_DIST:
                    currently_touching.add(idx)

                    # ── new contact → count hit ──────────────────────────────
                    if idx not in self._touching[a]:
                        self._obstacle_hits[a] += 1
                        infos[a]["obstacle_hits"] = self._obstacle_hits[a]

                        # Slingshot check: does the push move us toward x=0?
                        if dist > 0.001:
                            push_dir_x = diff[0] / dist
                            # Push moves toward pad if sign(push) != sign(x)
                            # i.e. push reduces |x|
                            toward_pad = (push_dir_x * agent_x) < 0
                            if toward_pad:
                                rewards[a] += SLINGSHOT_BONUS
                                infos[a]["slingshot"] = True
                            else:
                                rewards[a] += OBSTACLE_PENALTY
                        else:
                            rewards[a] += OBSTACLE_PENALTY

                    # ── physical push: repel lander away from obstacle ───────
                    if dist > 0.001:
                        push_dir = diff / dist
                        try:
                            inner = self._envs[a].unwrapped
                            body = inner.lander
                            body.linearVelocity = (
                                body.linearVelocity[0] + push_dir[0] * OBSTACLE_PUSH_STRENGTH,
                                body.linearVelocity[1] + push_dir[1] * OBSTACLE_PUSH_STRENGTH,
                            )
                        except Exception:
                            pass

                elif dist < PROXIMITY_DANGER_DIST:
                    # ── proximity warning: mild danger signal ─────────────────
                    rewards[a] += PROXIMITY_DANGER_COST

            self._touching[a] = currently_touching

            # ── 3 strikes → game over ────────────────────────────────────────
            if self._obstacle_hits[a] >= OBSTACLE_MAX_HITS:
                terminations[a] = True
                self._crashed[a] = True
                rewards[a] += COLLISION_PENALTY

        # ── landing approach shaping (reward reducing |x|) ───────────────────
        for a in self.agents:
            if terminations[a] or truncations[a]:
                continue
            curr_abs_x = abs(float(self._raw_obs[a][0]))
            prev_abs_x = self._prev_abs_x.get(a, curr_abs_x)
            rewards[a] += APPROACH_SHAPING * (prev_abs_x - curr_abs_x)
            self._prev_abs_x[a] = curr_abs_x

        observations = self._make_obs()

        # Remove agents that are fully done
        self.agents = [
            a for a in self.agents
            if not (terminations[a] or truncations[a])
        ]

        # Ensure all possible_agents have entries (SuperSuit requirement)
        for a in self.possible_agents:
            if a not in rewards:
                rewards[a] = 0.0
                terminations[a] = True
                truncations[a] = False
                infos[a] = {}
            if a not in observations:
                observations[a] = np.zeros(self._obs_dim, dtype=np.float32)

        return observations, rewards, terminations, truncations, infos

    def render(self):
        if self.render_mode is None:
            return None

        # Get the base frame from the underlying env (rgb_array)
        frame = self._envs["lander_0"].render()
        if frame is None:
            return None

        if self.render_mode == "human":
            import pygame

            # Initialise our own display window on first call
            if not hasattr(self, "_screen") or self._screen is None:
                pygame.display.init()
                self._screen = pygame.display.set_mode(
                    (frame.shape[1], frame.shape[0])
                )
                pygame.display.set_caption("Cooperative Lunar Lander")
                if not pygame.font.get_init():
                    pygame.font.init()
                self._font = pygame.font.SysFont("monospace", 14, bold=True)

            # Blit the base frame (numpy H×W×3 → pygame W×H×3)
            surf = pygame.surfarray.make_surface(frame.transpose(1, 0, 2))
            self._screen.blit(surf, (0, 0))

            # Draw obstacles on top
            if hasattr(self, "_obstacle_pos"):
                helipad_y = _VIEWPORT_H / _SCALE / 4
                for idx in range(N_OBSTACLES):
                    ox, oy = self._obstacle_pos[idx]
                    # normalised obs → world coords
                    wx = ox * (_VIEWPORT_W / _SCALE / 2) + _VIEWPORT_W / _SCALE / 2
                    wy = oy * (_VIEWPORT_H / _SCALE / 2) + helipad_y + _LEG_DOWN / _SCALE
                    # world → screen (pixel) coords
                    sx = int(wx * _SCALE)
                    sy = int(_VIEWPORT_H - wy * _SCALE)
                    r_px = max(int(OBSTACLE_DIST * 10 * _SCALE / 2), 6)
                    # danger zone ring
                    pygame.draw.circle(self._screen, (255, 60, 60), (sx, sy), r_px + 5, 2)
                    # dark asteroid body
                    pygame.draw.circle(self._screen, (140, 60, 25), (sx, sy), r_px)
                    # lighter edge highlight
                    pygame.draw.circle(self._screen, (210, 120, 70), (sx, sy), r_px, 2)
                    # small bright core
                    pygame.draw.circle(self._screen, (180, 100, 50), (sx, sy), max(r_px // 3, 2))

            # Draw hit counters (HUD)
            if hasattr(self, "_obstacle_hits"):
                y_offset = 8
                for a in self.possible_agents:
                    hits = self._obstacle_hits.get(a, 0)
                    colour = (255, 80, 80) if hits >= OBSTACLE_MAX_HITS - 1 else (255, 255, 255)
                    hearts = "♥" * max(OBSTACLE_MAX_HITS - hits, 0) + "♡" * hits
                    label = self._font.render(
                        f"{a}: {hearts}", True, colour
                    )
                    self._screen.blit(label, (8, y_offset))
                    y_offset += 18

            pygame.event.pump()
            pygame.display.flip()
            return None

        # render_mode == "rgb_array"
        return frame

    def close(self):
        for e in self._envs.values():
            e.close()
        # Clean up our custom display
        if hasattr(self, "_screen") and self._screen is not None:
            import pygame
            pygame.display.quit()
            self._screen = None

    # ── helpers ───────────────────────────────────────────────────────────────

    def _make_obs(self) -> dict[str, np.ndarray]:
        """Concatenate own obs + other obs + obstacle (pos, vel)."""
        obs = {}
        all_agents = self.possible_agents
        # Interleave pos and vel: [x0, y0, vx0, vy0, x1, y1, vx1, vy1, ...]
        flat_obstacles = np.column_stack([
            self._obstacle_pos, self._obstacle_vel
        ]).flatten().astype(np.float32)  # (N_OBSTACLES * 4,)

        for agent in all_agents:
            if agent not in self._raw_obs:
                continue
            other = [a for a in all_agents if a != agent][0]
            other_obs = self._raw_obs.get(
                other, np.zeros(8, dtype=np.float32)
            )
            obs[agent] = np.concatenate(
                [self._raw_obs[agent], other_obs, flat_obstacles]
            )
        return obs