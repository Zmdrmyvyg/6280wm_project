from pathlib import Path
import torch
from torch import nn
from world_model.fourier_dynamics import FourierDynamics
class StackFourier(nn.Module):
    def __init__(self, config, z_mean, z_std, a_mean, a_std):
        super().__init__()
        self.config = config
        self.dynamics = FourierDynamics(latent_dim=config.get('latent_dim', 192), action_dim=25,
            num_frequencies=config.get('frequencies', 768), learnable_frequencies=True)
        for name, data in [('z_mean', z_mean), ('z_std', z_std), ('a_mean', a_mean), ('a_std', a_std)]:
            self.register_buffer(name, torch.as_tensor(data, dtype=torch.float32))

    def normalize_z(self, z):
        return (z-self.z_mean)/self.z_std.clamp_min(self.config.get('z_std_floor',.01))

    def controls(self, native):
        return (native-self.a_mean)/self.a_std.clamp_min(.01)

    def terminal(self, z, native):
        for u in self.controls(native).unbind(-2):
            z = self.dynamics(z, u)
        return z

    def block_rollout(self, z, native):
        states = []
        for block in native.unbind(-3):
            z = self.terminal(z, block)
            states.append(z)
        return torch.stack(states, -2)

    def save(self, path, **extra):
        path = Path(path)
        tmp = path.with_suffix('.partial')
        torch.save(dict(config=self.config, state_dict=self.state_dict(), **extra), tmp)
        tmp.replace(path)

def load_fourier(path, device='cuda'):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    s = ckpt['state_dict']
    model = StackFourier(ckpt['config'], *[s[k] for k in ['z_mean', 'z_std', 'a_mean', 'a_std']])
    model.load_state_dict(s)
    return model.to(device).eval().requires_grad_(False), ckpt
