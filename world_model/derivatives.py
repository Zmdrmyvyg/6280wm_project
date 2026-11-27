"""Exact Jacobians,contracting the control head before state differentiation."""
import torch

@torch.no_grad()
def step_with_jacobians(dynamics,z,u):
    d=dynamics.latent_dim
    pf=dynamics.omega_f@z;pg=dynamics.omega_g@z
    ff=torch.cat((pf.sin(),pf.cos()));fg=torch.cat((pg.sin(),pg.cos()))
    df=torch.cat((pf.cos(),-pf.sin()));dg=torch.cat((pg.cos(),-pg.sin()))
    b=dynamics.control_raw+(dynamics.fourier_g@fg).reshape(d,-1)
    contracted=(dynamics.fourier_g.reshape(d,len(u),-1)*u[None,:,None]).sum(1)
    a=torch.eye(d,device=z.device,dtype=z.dtype)+dynamics.autonomous_matrix
    a=a+(dynamics.fourier_f*df)@torch.cat((dynamics.omega_f,dynamics.omega_f))
    a=a+(contracted*dg)@torch.cat((dynamics.omega_g,dynamics.omega_g))
    return dynamics(z,u),a,b

@torch.no_grad()
def terminal_jacobian(dynamics,z,controls):
    pairs=[]
    for u in controls:
        z,a,b=step_with_jacobians(dynamics,z,u);pairs.append((a,b))
    tangent=torch.eye(dynamics.latent_dim,device=z.device,dtype=z.dtype);pieces=[]
    for a,b in reversed(pairs):pieces.append(tangent@b);tangent=tangent@a
    return z,torch.cat(pieces[::-1],dim=1)
