"""Policy-seeded grasp memory and stereo visual feedback for box stacking.

Inspired by the Team 06 December 1 presentation. The frozen policy and world
model plan the first lift. Subsequent recovery and placement use RGB and
actuator targets integrated from the agent's own commands.
"""

from collections import deque

import numpy as np

from planners.frozen.path_cost_agent import PathCostPlanningAgent
from planners.stereo.rgb_recovery_agent import (
    CENTER_OFFSET, PAD_XY, RGBGraspRecovery, WRIST_MAX, WRIST_MIN,
)
from planners.stereo.stereo_boxes import locate_boxes


class VisualStacking(RGBGraspRecovery):
    """Reuse grasp poses and place boxes over the current tower from two views."""

    def __init__(self, first_lift_deadline=64, use_memory=True):
        self.first_lift_deadline = first_lift_deadline
        self.use_memory = use_memory
        super().__init__()

    def reset(self, init_frame):
        super().reset(init_frame)
        self.phase = 'policy'
        self.blocks = 0
        self.memory = None
        self.first_lift = None
        self.grasp_history = deque(maxlen=28)
        self.failures = []
        self.unseen = 0
        self.events = []
        self.placement_hint = None
        self.gripper_offset = CENTER_OFFSET.copy()

    def _set_phase(self, phase):
        self.phase, self.age = phase, 0
        self.events.append((self.blocks, phase))

    @staticmethod
    def _center(box):
        return np.asarray(box.center)

    def _visible_held(self, boxes):
        grip = self.wrist + self.gripper_offset
        matches = [box for box in boxes if box.color == self.target.color
                   and box.confidence >= .22 and np.linalg.norm(self._center(box) - grip) < .065]
        return min(matches, key=lambda box: np.linalg.norm(self._center(box) - grip), default=None)

    def _begin_transport(self, box=None):
        if box is not None and min(box.pixel_counts) >= 10:
            self.gripper_offset = self._center(box) - self.wrist
        self.support_xy, self.support_height = self._support(self.previous, box)
        self.transport_z = max(.175, self.support_height + self.target.size[2] / 2 + .075)
        self.unseen = 0
        self._set_phase('transport')

    def _policy_lift(self, boxes):
        grip = self.wrist + CENTER_OFFSET
        candidates = [box for box in boxes if box.confidence >= .24
                      and box.center[2] > box.size[2] / 2 + .043
                      and np.linalg.norm(self._center(box) - grip) < .055
                      and np.linalg.norm(self._center(box)[:2] - PAD_XY) > .11]
        held = min(candidates, key=lambda box: np.linalg.norm(self._center(box) - grip), default=None)
        confirmed = (held is not None and self.first_lift is not None and held.color == self.first_lift.color)
        self.first_lift = held
        if not confirmed:
            return False
        self.target = held
        self.closed_fingers = self.fingers.copy()
        self._configure_grasp(held)
        self.closed_fingers = self.fingers.copy()
        self.gripper_offset = self._center(held) - self.wrist
        if self.use_memory:
            # Estimate the pickup pose from the lowest nearby commanded wrist state.
            near = [wrist for wrist in self.grasp_history
                    if np.linalg.norm(wrist[:2] + self.gripper_offset[:2] - held.center[:2]) < .055]
            pickup_z = min((wrist[2] for wrist in near), default=.07)
            self.memory = (self.gripper_offset.copy(), self.closed_fingers.copy(),
                           float(np.clip(held.size[2] / 2 - pickup_z, -.049, -.019)), held.size[0])
        self._begin_transport(held)
        return True

    def _support(self, boxes, held=None):
        tower = [box for box in boxes if box is not held and box.confidence > .19
                 and np.linalg.norm(self._center(box)[:2] - PAD_XY) < .066 and box.center[2] > .010]
        if not tower:
            if self.placement_hint is not None and self.blocks - self.placement_hint[2] < 20:
                return self.placement_hint[:2]
            return PAD_XY.copy(), 0.
        top = max(tower, key=lambda box: box.center[2])
        # Keep the stack inside the goal region while allowing small load-balancing corrections.
        center = np.clip(self._center(top)[:2], PAD_XY - .030, PAD_XY + .030)
        height = top.center[2] + top.size[2] / 2
        if self.placement_hint is not None and self.blocks - self.placement_hint[2] < 20:
            prior_center, prior_height, _ = self.placement_hint
            if height < prior_height - .026:
                return prior_center, prior_height
        return center, float(height)

    def _choose_box(self, boxes):
        free = [box for box in boxes if box.confidence >= .26 and min(box.pixel_counts) >= 7
                and abs(box.center[2] - box.size[2] / 2) < .023
                and np.linalg.norm(self._center(box)[:2] - PAD_XY) > .055]
        if not free:
            return False

        def priority(box):
            center = self._center(box)
            failures = sum(np.linalg.norm(center[:2] - failed) < .044 for failed in self.failures)
            travel = np.linalg.norm(center[:2] - self.wrist[:2] - CENTER_OFFSET[:2])
            return 3 * failures + travel + 4 * box.size[2] - 2 * box.size[0]

        self.target = min(free, key=priority)
        self._configure_grasp(self.target)
        self._use_grasp_memory()
        self.clearance = max(.23, self.wrist[2])
        self._set_phase('raise')
        return True

    def _use_grasp_memory(self):
        self.gripper_offset = np.r_[self.target.center[:2], self.target.size[2] / 2] - self.grasp_wrist
        if self.memory is None:
            return
        offset, closed, pickup_z, width = self.memory
        self.gripper_offset[:2] = .65 * self.gripper_offset[:2] + .35 * offset[:2]
        self.gripper_offset[2] = .6 * self.gripper_offset[2] + .4 * pickup_z
        if abs(self.target.size[0] - width) <= .006:
            self.closed_fingers = .65 * self.closed_fingers + .35 * closed
        self.grasp_wrist = np.r_[self.target.center[:2], self.target.size[2] / 2] - self.gripper_offset

    def _pickup(self, boxes):
        wrist = self.wrist.copy()
        speed = [.009, .009, .008]
        fingers = self.open_fingers
        phase = self.phase
        if phase == 'raise':
            wrist[2] = self.clearance
        elif phase == 'cross':
            wrist = np.r_[self.grasp_wrist[:2], self.clearance]
        elif phase == 'descend':
            wrist = self.grasp_wrist
            speed[2] = .004
        elif phase == 'close':
            wrist = self.grasp_wrist
            fingers = self.closed_fingers
        else:
            wrist = np.r_[self.grasp_wrist[:2], max(.210, self.grasp_wrist[2] + .10)]
            fingers = self.closed_fingers
            speed[2] = .006
        reached = np.linalg.norm(wrist - self.wrist) < .004
        if phase == 'raise' and reached:
            self._set_phase('cross')
        elif phase == 'cross' and reached:
            matches = [box for box in boxes if box.color == self.target.color and min(box.pixel_counts) >= 8
                       and np.linalg.norm(self._center(box) - self._center(self.target)) < .045]
            if matches:
                self.target = min(matches, key=lambda box: np.linalg.norm(self._center(box) - self._center(self.target)))
                self._configure_grasp(self.target)
                self._use_grasp_memory()
            self._set_phase('descend')
        elif phase == 'descend' and reached:
            self._set_phase('close')
        elif phase == 'close' and self.age >= 5:
            self._set_phase('lift')
        elif phase == 'lift' and reached:
            held = self._visible_held(boxes)
            if held is not None and held.center[2] > .10:
                self._begin_transport(held)
            elif self.age >= 9:
                self.failures.append(self._center(self.target)[:2])
                self._set_phase('seek')
        return self._action_block(wrist, fingers, speed, .055 if phase == 'close' else .15)

    def _place(self, boxes):
        phase = self.phase
        speed = [.006, .006, .006]
        fingers = self.closed_fingers
        held = self._visible_held(boxes)
        if phase == 'transport':
            if held is not None and min(held.pixel_counts) >= 12:
                observed = np.clip(self._center(held) - self.wrist, CENTER_OFFSET - .040, CENTER_OFFSET + .040)
                self.gripper_offset = .55 * self.gripper_offset + .45 * observed
            self.unseen = self.unseen + 1 if held is None else 0
            if self.unseen > 7:
                self.failures.append(self._center(self.target)[:2])
                self._set_phase('seek')
            wrist = np.r_[self.support_xy, self.transport_z] - self.gripper_offset
            if np.linalg.norm(wrist - self.wrist) < .008:
                self._set_phase('lower')
        elif phase == 'lower':
            wrist = np.r_[self.support_xy, self.support_height + self.target.size[2] / 2 + .002] - self.gripper_offset
            speed = [.003, .003, .0027]
            if np.linalg.norm(wrist - self.wrist) < .004:
                self.release_wrist = wrist
                self._set_phase('release')
        elif phase == 'release':
            wrist = self.release_wrist
            fingers = self.open_fingers
            if self.age >= 5:
                self._set_phase('retreat')
        else:
            wrist = np.r_[self.release_wrist[:2], min(.70, self.release_wrist[2] + .13)]
            fingers = self.open_fingers
            if self.age >= 6:
                top_xy, height = self._support(boxes)
                if height >= self.support_height + self.target.size[2] * .6:
                    self.placement_hint = (top_xy, height, self.blocks)
                    self.failures.clear()
                else:
                    self.failures.append(self._center(self.target)[:2])
                self._set_phase('seek')
        wrist = np.clip(wrist, WRIST_MIN, WRIST_MAX)
        return self._action_block(wrist, fingers, speed, .035 if phase == 'release' else .15)

    def propose(self, frame):
        self.blocks += 1
        self.age += 1
        self.previous = locate_boxes(frame, self.previous)
        if self.phase == 'policy':
            self.grasp_history.append(self.wrist.copy())
            if not self._policy_lift(self.previous):
                if self.blocks < self.first_lift_deadline:
                    return None
                self._set_phase('seek')
        if self.phase == 'seek' and not self._choose_box(self.previous):
            return np.zeros((5, 25), dtype=np.float32)
        if self.phase in ('raise', 'cross', 'descend', 'close', 'lift'):
            return self._pickup(self.previous)
        return self._place(self.previous)


class GraspMemoryPlanningAgent(PathCostPlanningAgent):
    """Plan the first lift with frozen models and reuse it with image feedback."""

    def __init__(self, policy_path, device='cuda', first_lift_deadline=64, use_memory=True,
                 candidates=16, execute=2, **kwargs):
        self.visual = VisualStacking(first_lift_deadline, use_memory)
        super().__init__(policy_path, device, candidates=candidates, execute=execute, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.visual.reset(init_frame)

    def step(self, frame):
        block = self.visual.propose(frame)
        if block is None:
            block = super().step(frame)
        self.visual.record(block)
        return block
