"""Frozen-model planner with RGB-triggered grasp recovery.

The recovery strategy is independently implemented from the raise/open/reset
and scripted pickup described by CIS 6280 Team 16 (December 1, slides 7 and 10).
Its inputs are the episode's supplied images, the controller's own action
history, and the public hand's fixed geometry and actuator calibration.
"""

from functools import lru_cache
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch

from assignment.training.planning import agent as course_agent
from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from planners.frozen.path_cost_agent import PathCostPlanningAgent
from planners.stereo.stereo_boxes import locate_boxes


ASSETS = Path(course_agent.__file__).resolve().parents[3] / 'assets'
ACTION_SCALE = np.r_[np.full(3, .015), np.full(RAW_ACTION_DIM - 3, .15)]
WRIST_MIN = np.array([-.5, -.5, .03])
WRIST_MAX = np.array([.5, .5, .75])
START_BOX_XY = np.array([-.17, -.15])
CENTER_OFFSET = np.array([.115, 0., -.035])
PAD_XY = np.array([.16, 0.])


@lru_cache(maxsize=1)
def hand_calibration():
    """Read static actuator ranges and the released IK hand poses."""
    calibrations = json.loads((ASSETS / 'sharpa-size-grasps.json').read_text())
    joint_names = calibrations['joint_names']
    hand = ElementTree.parse(ASSETS / 'sharpa/wave_01/right_sharpa_wave/right_sharpa_wave.xml')
    ranges = {
        joint.get('name'): np.fromstring(joint.get('range'), sep=' ')
        for joint in hand.findall('.//worldbody//joint[@range]')
    }
    limits = np.stack([ranges[name] for name in joint_names])
    profiles = calibrations['profiles']
    widths = np.array([profile['edge_mm'] for profile in profiles]) * .001
    centers = np.array([profile['grasp_center_local'] for profile in profiles])
    closed = np.array([profile['closed'] for profile in profiles])
    initial_fingers = np.array(profiles[1]['open'])
    flexion = np.array([name.endswith(('MCP_FE', 'PIP', 'DIP', 'IP')) for name in joint_names])
    return widths, centers, closed, limits, initial_fingers, flexion


class RGBGraspRecovery:
    """Recover an empty, stalled hand using visible free boxes and bounded actions."""

    def __init__(self, stall_blocks=30, cooldown_blocks=24, progress_radius=.075):
        if stall_blocks < 1 or cooldown_blocks < 0:
            raise ValueError('stall_blocks must be positive and cooldown_blocks must be nonnegative')
        if progress_radius <= 0:
            raise ValueError('progress_radius must be positive')
        self.stall_blocks = stall_blocks
        self.cooldown_blocks = cooldown_blocks
        self.progress_radius = progress_radius
        self.reset(None)

    def reset(self, init_frame):
        self.previous = locate_boxes(init_frame) if init_frame is not None else []
        nearby = [box for box in self.previous if np.linalg.norm(np.asarray(box.center[:2]) - START_BOX_XY) < .035]
        start_xy = nearby[0].center[:2] if nearby else START_BOX_XY
        self.wrist = np.r_[start_xy, .17] - CENTER_OFFSET
        self.fingers = hand_calibration()[4].copy()
        self.phase = None
        self.target = None
        self.attempted_box = None
        self.held_box = None
        self.age = self.still = self.cooldown = self.tower_count = self.hold_grace = 0
        self.attempts = self.lifts = 0

    def _classify(self, boxes):
        free_boxes, tower_boxes, holding = [], [], None
        grip = self.wrist + CENTER_OFFSET
        for box in boxes:
            center = np.asarray(box.center)
            bottom = center[2] - box.size[2] / 2
            on_pad = np.linalg.norm(center[:2] - PAD_XY) < self.progress_radius
            near_hand = np.linalg.norm(center - grip) < .065
            if near_hand and bottom > .025 and box.confidence >= .18:
                holding = box
            elif on_pad and -.025 < bottom < .24 and box.confidence >= .20:
                tower_boxes.append(box)
            elif not on_pad and -.018 < bottom < .022 and box.confidence >= .25:
                free_boxes.append(box)
        return free_boxes, tower_boxes, holding

    def _start(self, free_boxes):
        if self.attempted_box is not None:
            alternatives = [box for box in free_boxes
                            if np.linalg.norm(np.asarray(box.center) - self.attempted_box) > .055]
            free_boxes = alternatives or free_boxes
        self.target = min(
            free_boxes,
            key=lambda box: np.linalg.norm(np.asarray(box.center[:2]) - self.wrist[:2] - CENTER_OFFSET[:2]),
        )
        self.attempted_box = np.asarray(self.target.center)
        self.attempts += 1
        self.still = 0
        self.age = 0
        self.phase = 'raise'
        self.clearance = max(.415, self.wrist[2])
        self._configure_grasp(self.target)

    def _configure_grasp(self, box):
        widths, centers, closed, limits, self.open_fingers, flexion = hand_calibration()
        width = float(np.mean(box.size[:2]))
        center = np.array([np.interp(width, widths, column) for column in centers.T])
        grip_offset = np.array([center[2], center[1], -center[0]])
        # A free upright box's vertical center is constrained by the tabletop.
        source = np.r_[box.center[:2], box.size[2] / 2]
        self.grasp_wrist = source - grip_offset
        self.lift_height = self.grasp_wrist[2] + .135
        closure = np.array([np.interp(width, widths, column) for column in closed.T])
        squeeze = .20 if box.color == 'purple' else .10
        if width >= .058:
            squeeze = .30
        self.closed_fingers = np.clip(closure + squeeze * flexion, limits[:, 0], limits[:, 1])

    def _finish(self, held):
        self.phase = None
        self.cooldown = self.cooldown_blocks
        self.still = 0
        if held is not None:
            self.lifts += 1
            self.hold_grace = self.cooldown_blocks

    def _action_block(self, wrist_target, finger_target, wrist_speed, finger_speed=.15):
        move_limit = np.r_[wrist_speed, np.full(RAW_ACTION_DIM - 3, finger_speed)]
        delta = np.r_[wrist_target - self.wrist, finger_target - self.fingers]
        # Split the requested movement into bounded per-control increments.
        remaining = np.abs(delta) - np.arange(STRIDE)[:, None] * move_limit
        increments = np.sign(delta) * np.clip(remaining, 0., move_limit)
        return (increments / ACTION_SCALE).astype(np.float32)

    def _command(self, free_boxes):
        wrist_target = self.wrist.copy()
        fingers = self.open_fingers
        speed = [.008, .008, .008]
        finger_speed = .15
        if self.phase == 'raise':
            wrist_target[2] = self.clearance
        elif self.phase == 'cross':
            wrist_target = np.r_[self.grasp_wrist[:2], self.clearance]
        elif self.phase == 'lower':
            wrist_target = self.grasp_wrist
            speed[2] = .004
        elif self.phase == 'close':
            wrist_target = self.grasp_wrist
            fingers = self.closed_fingers
            finger_speed = .055
        else:
            wrist_target = np.r_[self.grasp_wrist[:2], self.lift_height]
            fingers = self.closed_fingers
            speed[2] = .006
        wrist_target = np.clip(wrist_target, WRIST_MIN, WRIST_MAX)
        reached = np.linalg.norm(wrist_target - self.wrist) < .004
        age = self.age
        self.age += 1
        if self.phase == 'raise' and reached:
            self.phase, self.age = 'cross', 0
        elif self.phase == 'cross' and reached:
            # Reacquire the box after the open hand stops occluding its top.
            matches = [box for box in free_boxes if self.target.color == box.color
                       and np.linalg.norm(np.asarray(box.center[:2]) - self.grasp_wrist[:2] - CENTER_OFFSET[:2]) < .035]
            if matches:
                self._configure_grasp(max(matches, key=lambda box: box.confidence))
            self.phase, self.age = 'lower', 0
        elif self.phase == 'lower' and reached and age >= 2:
            self.phase, self.age = 'close', 0
        elif self.phase == 'close' and age >= 5:
            self.phase, self.age = 'lift', 0
        elif self.phase == 'lift' and reached and age >= 5:
            self._finish(self.held_box)
        return self._action_block(wrist_target, fingers, speed, finger_speed)

    def propose(self, frame):
        """Return a recovery block when taking control, otherwise return None."""
        self.previous = locate_boxes(frame, self.previous)
        free_boxes, tower_boxes, self.held_box = self._classify(self.previous)
        count = len(tower_boxes)
        self.hold_grace = self.cooldown_blocks if self.held_box is not None else max(0, self.hold_grace - 1)
        self.still = 0 if self.hold_grace > 0 or count > self.tower_count else self.still + 1
        self.tower_count = count
        self.cooldown = max(0, self.cooldown - 1)
        if (self.phase is None and self.cooldown == 0 and self.hold_grace == 0 and count < 4
                and self.still >= self.stall_blocks and free_boxes):
            self._start(free_boxes)
        if self.phase in ('raise', 'cross', 'lower') and self.held_box is not None:
            self._finish(self.held_box)
        return self._command(free_boxes) if self.phase is not None else None

    def record(self, block):
        """Integrate issued target increments and the public actuator limits."""
        limits = hand_calibration()[3]
        for action in block:
            update = np.clip(action, -1, 1) * ACTION_SCALE
            self.wrist = np.clip(self.wrist + update[:3], WRIST_MIN, WRIST_MAX)
            self.fingers = np.clip(self.fingers + update[3:], limits[:, 0], limits[:, 1])


class RGBRecoveryPlanningAgent(PathCostPlanningAgent):
    """Use frozen-model planning normally and recover stalled grasps with RGB."""

    def __init__(self, policy_path, device='cuda', recovery_after=30, recovery_cooldown=24, **kwargs):
        self.recovery = RGBGraspRecovery(stall_blocks=recovery_after, cooldown_blocks=recovery_cooldown)
        super().__init__(policy_path, device, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.recovery.reset(init_frame)

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        block = self.recovery.propose(frame)
        if block is None:
            block = super().step(frame)
        else:
            # Feed the world model the executed recovery actions at the handoff.
            self.queue.clear()
            latent = self._encode(frame[None])[0]
            self.frames = (self.frames + [latent])[-self.encoder.cfg.context:]
            normalized = (latent - self.z_mean) / self.z_std
            self.history = (self.history + [normalized])[-self.policy.cfg.context:]
            self.goal_index(latent)
            action = (block.reshape(-1) - self.a_mean) / self.a_std
            self.executed.append(torch.from_numpy(action).to(self.device))
        self.recovery.record(block)
        return block
