"""Actual selected-checkpoint parity and constraints;no task-score claims."""
import copy,importlib.util,json,unittest
from pathlib import Path
import numpy as np
import torch
from common.config import PROJECT_ROOT,load_config,add_course_path
from policy.agent import Agent as PolicyAgent,planning_clock
from policy.backbone import DFPolicy,PolicyConfig
from policy.model import GoalPolicy
from planner.controller import Agent as Planner
from world_model.model import load_fourier
from planner.wrist_math import terminal_wrist_jacobian

class SelectedPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.blob=torch.load(PROJECT_ROOT/'checkpoints/policy.pt',map_location='cpu',weights_only=False)
        with np.load(PROJECT_ROOT/'checkpoints/goals.npz') as f:
            cls.scene=int(f['seeds'][0]);cls.goals=f['sub_frames'][0,:int(f['sub_count'][0])].copy()
    def test_selected_policy_exact_original_goal_adapter(self):
        path=PROJECT_ROOT/'provenance/frozen_sources/goal_fm_20261127__model.py'
        spec=importlib.util.spec_from_file_location('original_goal_model',path);original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
        a=GoalPolicy(DFPolicy(PolicyConfig(**self.blob['config']))).eval()
        b=original.GoalPolicy(DFPolicy(PolicyConfig(**self.blob['config']))).eval()
        a.load_state_dict(self.blob['state_dict'],strict=True);b.load_state_dict(self.blob['state_dict'],strict=True)
        rng=torch.Generator().manual_seed(51);z=torch.randn(1,3,768,generator=rng);goal=torch.randn(1,768,generator=rng);remaining=torch.tensor([16])
        ga=torch.Generator().manual_seed(42);gb=torch.Generator().manual_seed(42)
        with torch.no_grad():x=a.sample(z,goal,remaining,16,10,0,ga);y=b.sample(z,goal,remaining,16,10,0,gb)
        torch.testing.assert_close(x,y,atol=0,rtol=0);self.assertTrue(torch.equal(ga.get_state(),gb.get_state()))
    def test_goal_clock(self):
        self.assertEqual(planning_clock(15,len(self.goals)),(0,1))
        self.assertEqual(planning_clock(16,len(self.goals)),(1,16))
        self.assertEqual(planning_clock(358,len(self.goals)),(len(self.goals)-1,1))
        self.assertEqual(load_config('planner')['cumulative_wrist_command_budget_m'],.002)
    def test_real_image_actions_and_anchor_match(self):
        a=PolicyAgent(PROJECT_ROOT/'checkpoints/policy.pt',PROJECT_ROOT/'checkpoints/encoder.pt','cpu')
        b=Planner(PROJECT_ROOT,'anchor',device='cpu');b.scene_seed=self.scene
        a.reset(self.goals,self.goals[0],42);b.reset(self.goals,self.goals[0],42)
        for frame in self.goals[:2]:
            x=a.step(frame);y=b.step(frame)
            np.testing.assert_allclose(x,y,atol=5e-6,rtol=1e-5)
            self.assertTrue(torch.equal(a.generator.get_state(),b.generator.get_state()))
    def test_three_real_image_planner_routes(self):
        a=Planner(PROJECT_ROOT,'cem',device='cpu');a.scene_seed=self.scene
        for variant in ('cem','sqp','sqp_tvlqr'):
            a.variant=variant;a.reset(self.goals,self.goals[0],42);a.observation=14
            for frame in self.goals[:2]:
                state=a.generator.get_state().clone();history=list(a.history)
                _,_,anchor=a.anchor(frame)
                a.generator.set_state(state);a.history=history
                action=a.step(frame)
                self.assertEqual(action.shape,(5,25));self.assertTrue(np.isfinite(action).all());self.assertLessEqual(np.abs(action).max(),1)
                np.testing.assert_array_equal(action[:,3:],anchor[0,:,3:].numpy())
                self.assertLessEqual(float(a.wrist_offset.abs().max()),.0020001)
    def test_fourier_exact_directional_derivative(self):
        model,_=load_fourier(PROJECT_ROOT/'checkpoints/wm.pt','cpu')
        rng=torch.Generator().manual_seed(12);z=torch.randn(768,generator=rng)*.1;u=torch.randn(10,25,generator=rng)*.1;v=torch.randn(10,25,generator=rng);v[5:]=0;v[:,3:]=0
        end,jac=terminal_wrist_jacobian(model.dynamics,z,u)
        def rollout(x):
            state=z
            for action in x:state=model.dynamics(state,action)
            return state
        _,jvp=torch.autograd.functional.jvp(rollout,u,v)
        torch.testing.assert_close(end,rollout(u),atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(jac@v[:5,:3].flatten(),jvp,atol=1e-5,rtol=1e-4)
if __name__=='__main__':unittest.main(verbosity=2)
