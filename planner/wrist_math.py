"""Exact first-block wrist sensitivities and finger-preserving TV-LQR."""
import torch
from world_model.derivatives import step_with_jacobians


@torch.no_grad()
def terminal_wrist_jacobian(dynamics, z, controls):
    d = dynamics.latent_dim
    sensitivity = torch.zeros(d, 15, device=z.device, dtype=z.dtype)
    for t, u in enumerate(controls):
        pf, pg = dynamics.omega_f@z, dynamics.omega_g@z
        df = torch.cat((pf.cos(), -pf.sin()))
        dg = torch.cat((pg.cos(), -pg.sin()))
        fg = torch.cat((pg.sin(), pg.cos()))
        contracted = (dynamics.fourier_g.reshape(d, len(u), -1)*u[None, :, None]).sum(1)
        sf, sg = dynamics.omega_f@sensitivity, dynamics.omega_g@sensitivity
        tangent = sensitivity+dynamics.autonomous_matrix@sensitivity
        tangent += (dynamics.fourier_f*df)@torch.cat((sf, sf))
        tangent += (contracted*dg)@torch.cat((sg, sg))
        if t < 5:
            b = dynamics.control_raw+(dynamics.fourier_g@fg).reshape(d, -1)
            tangent[:, t*3:t*3+3] += b[:, :3]
        z = dynamics(z, u);sensitivity = tangent
    return z, sensitivity


@torch.no_grad()
def wrist_feedback(model, z, native):
    controls = model.controls(native);states = [z];alist, blist = [], []
    for commands in controls:
        state = states[-1]
        ap = torch.eye(z.numel(), device=z.device)
        bp = state.new_zeros(z.numel(), 0)
        for command in commands:
            state, a, b = step_with_jacobians(model.dynamics, state, command)
            ap = a@ap;bp = torch.cat((a@bp, b[:, :3]), dim=1)
        states.append(state);alist.append(ap);blist.append(bp)
    p = torch.eye(z.numel(), device=z.device);q = p.clone()
    r = torch.eye(15, device=z.device);gains = []
    for a, b in reversed(list(zip(alist, blist))):
        k = torch.linalg.solve(r+b.T@p@b, b.T@p@a)
        p = q+a.T@p@(a-b@k);p = (p+p.T)*.5;gains.append(k)
    return torch.stack(states), torch.stack(gains[::-1]), controls
