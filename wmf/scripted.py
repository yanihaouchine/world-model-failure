"""Noisy scripted pick-and-place controller (fallback policy).

Phases: move above the cube, descend, close the gripper, carry the cube to the
goal. Gaussian noise on the action and a noisy perception of the cube position
make some episodes fail (missed grasp, cube dropped, too slow).
"""
import numpy as np


class ScriptedPolicy:
    def __init__(self, action_noise=0.3, pos_noise=0.01, gain=10.0, seed=0):
        self.action_noise = action_noise
        self.pos_noise = pos_noise
        self.gain = gain
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.phase = 0
        self.offset = self.rng.normal(0, self.pos_noise, 3)  # fixed per-episode perception error
        self.offset[2] = 0.0

    def __call__(self, obs: dict) -> np.ndarray:
        o = obs["observation"]
        grip, cube = o[0:3], o[3:6] + self.offset
        goal = obs["desired_goal"]
        a = np.zeros(4)
        above = cube + np.array([0, 0, 0.06])
        if self.phase == 0:                       # approach above the cube, open
            a[:3], a[3] = self.gain * (above - grip), 1.0
            if np.linalg.norm(above - grip) < 0.015:
                self.phase = 1
        elif self.phase == 1:                     # descend
            a[:3], a[3] = self.gain * (cube - grip), 1.0
            if np.linalg.norm(cube - grip) < 0.01:
                self.phase, self.close_steps = 2, 0
        elif self.phase == 2:                     # close
            a[3] = -1.0
            self.close_steps += 1
            if self.close_steps >= 3:
                self.phase = 3
        else:                                     # carry to the goal
            a[:3], a[3] = self.gain * (goal - grip), -1.0
        a[:3] += self.rng.normal(0, self.action_noise, 3)
        return np.clip(a, -1, 1).astype(np.float32)
