"""Validation-only early stopping with separate best and meaningful improvement."""
from dataclasses import dataclass,asdict
import math


@dataclass
class EarlyStopping:
    patience:int=5
    min_steps:int=20000
    min_relative_delta:float=.005
    best_score:float=float('inf')
    best_step:int=0
    reference_score:float=float('inf')
    bad_checks:int=0
    last_step:int=0

    @property
    def should_stop(self):
        return self.last_step>=self.min_steps and self.bad_checks>=self.patience

    def update(self,step,score):
        if step<=self.last_step:raise ValueError('Validation steps must increase')
        if self.patience<1 or not 0<=self.min_relative_delta<1:raise ValueError('Invalid early-stop settings')
        self.last_step=int(step)
        new_best=math.isfinite(score) and score<self.best_score
        if new_best:self.best_score=float(score);self.best_step=int(step)
        meaningful=math.isfinite(score) and score<self.reference_score*(1-self.min_relative_delta)
        if meaningful:self.reference_score=float(score);self.bad_checks=0
        elif step>=self.min_steps:self.bad_checks+=1
        return dict(new_best=new_best,meaningful=meaningful,should_stop=self.should_stop)

    def state_dict(self):return asdict(self)

    @classmethod
    def from_state_dict(cls,state):return cls(**state)
