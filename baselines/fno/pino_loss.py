# coding=utf-8
import numpy as np
import torch
import torch.nn as nn


def burger_1d_loss(pred, a, u, dx, dt):  #
    # pred,u: [bs,x,t,1]
    # ic and f loss only, because bc can be infered from data
    v_coeff= 0.001
    loss_fn = nn.MSELoss(reduction="mean")
    #ic
    ic_loss=loss_fn(pred[:,:],u[:,:])
    #f_loss
    # pred: [bs,x,t,1]
    du_t=(pred[:,:]-pred[:,:])/(2*dt)
    du_x=(pred[:,2:]-pred[:,:-2])/(2*dx)
    du_xx=(pred[:, 2:] -2*pred[:,1:-1] +pred[:, :-2]) / (dx**2)
    Df = du_t[:,1:-1] + du_x[:,:]*pred[:,1:-1] - v_coeff/np.pi*du_xx[:,:]
    f_loss=loss_fn(Df, torch.zeros_like(Df))
    return ic_loss, f_loss
    
    
def adv_1d_loss(pred, a, u, dx, dt):
    beta=0.1
    loss_fn = nn.MSELoss(reduction="mean")
    #ic
    ic_loss=loss_fn(pred[:,:,0],u[:,:,0])
    #f_loss
    # pred: [bs,x,t,1]
    du_t = (pred[:,:,2:]-pred[:,:,:-2])/(2*dt)
    du_x = (pred[:,2:]-pred[:,:-2])/(2*dx)
    Df = du_t[:,1:-1]+beta*du_x[:,:,1:-1]
    f_loss=loss_fn(Df,torch.zeros_like(Df))
    return ic_loss, f_loss

def diff_sorp_1d_loss(pred, a, u, dx, dt):  #
    D: float = 5e-4
    por: float = 0.29
    rho_s: float = 2880
    k_f: float = 3.5e-4
    n_f: float = 0.874
    loss_fn = nn.MSELoss(reduction="mean")
    ic_loss = loss_fn(pred[:,:,0],u[:,:,0])

    du_xx=(pred[:, 2:] -2*pred[:,1:-1] +pred[:, :-2]) / (dx**2)
    du_t = (pred[:,:,2:]-pred[:,:,:-2])/(2*dt)
    retardation_factor = 1 + ((1 - por) / por) * rho_s * k_f * n_f * (pred[:,1:-1,1:-1].clip(min=0) + 1e-6) ** (n_f - 1)
    Df= du_t[:,1:-1]-D/retardation_factor*du_xx[:,:,1:-1]

    f_loss=loss_fn(Df,torch.zeros_like(Df))
    return ic_loss, f_loss


def diff_react_1d_loss(pred, a, u, dx, dt):  #
    nu=0.5
    rho=1.0
    loss_fn = nn.MSELoss(reduction="mean")
    ic_loss = loss_fn(pred[:,:,0],u[:,:,0])

    du_xx=(pred[:, 2:] -2*pred[:,1:-1] +pred[:, :-2]) / (dx**2)
    du_t = (pred[:,:,2:]-pred[:,:,:-2])/(2*dt)
    Df= du_t[:,1:-1]-nu*du_xx[:,:,1:-1]-rho*pred[:,1:-1,1:-1]*(1.0-pred[:,1:-1,1:-1])
    f_loss = loss_fn(Df,torch.zeros_like(Df))
    return ic_loss, f_loss

def CFD_1d_loss(pred, a, u, dx, dt):
    zeta=0.1
    eta=0.1
    gamma = 5.0/3.0
    loss_fn = nn.MSELoss(reduction="mean")
    ic_loss = loss_fn(pred[:,:,0],u[:,:,0])

    h = pred[..., 0]  # rho
    p = pred[..., 1]  # p
    v = pred[..., 2]  # v
    E = p/(gamma - 1.) + 0.5 * h * v**2
    Fx = v * (E + p)

    dhv_x=((h*v)[:,2:]-(h*v)[:,:-2])/(2*dx)
    dh_t=(h[:,:,2:]-h[:,:,:-2])/(2*dt)
    dv_x=(v[:,2:]-v[:,:-2])/(2*dx)
    dv_t=(v[:,:,2:]-v[:,:,:-2])/(2*dt)
    dp_x=(p[:,2:]-p[:,:-2])/(2*dx)
    dFx_x=(Fx[:,2:]-Fx[:,:-2])/(2*dx)
    dE_t=(E[:,:,2:]-E[:,:,:-2])/(2*dt)
    dv_xx=(v[:, 2:] -2*v[:,1:-1] +v[:, :-2]) / (dx**2)

    eq1=dh_t[:,1:-1] + dhv_x[:,:,1:-1]
    eq2=h[:,1:-1,1:-1] * (dv_t[:,1:-1] + v[:,1:-1,1:-1] * dv_x[:,:,1:-1]) + dp_x[:,:,1:-1] - eta*dv_xx[:,:,1:-1] - (zeta+eta/3.0)*dv_xx[:,:,1:-1]
    eq3=dE_t[:,1:-1] + dFx_x[:,:,1:-1]
    f_loss = loss_fn(eq1,torch.zeros_like(eq1))+loss_fn(eq2,torch.zeros_like(eq2))+loss_fn(eq3,torch.zeros_like(eq3))
    return ic_loss, f_loss

def darcy_loss(pred, a, u, dx, dt=None):
    beta=1.0
    loss_fn = nn.MSELoss(reduction="mean")
    a=a.squeeze(-1)  # [bs, x, x, 1]
    du_x_= (pred[:,1:]-pred[:,:-1])/dx   # 1/2 step point
    du_y_= (pred[:,:,1:]-pred[:,:,:-1])/dx   # 1/2 step point
    ax_=(a[:,:-1]+a[:,1:])/2       # interpolating

    ay_=(a[:,:,1:]+a[:,:,:-1])/2
    Df= - ((ax_*du_x_)[:,1:,1:-1]-(ax_*du_x_)[:,:-1,1:-1]+(ay_*du_y_)[:,1:-1,1:]-(ay_*du_y_)[:,1:-1,:-1])/dx-beta
    f_loss= loss_fn(Df,torch.zeros_like(Df))
    return torch.tensor(0.0), f_loss  

def diff_react_2d_loss(pred, a, u, dx, dt):  #
    def reaction_1(u1,u2):
        k=5e-3
        return u1 - u1**3 - k - u2
    def reaction_2(u1,u2):
        return u1 - u2
    loss_fn = nn.MSELoss(reduction="mean")
    d1 = 1e-3
    d2 = 5e-3
    u1=pred[...,0]
    u2=pred[...,1]
    ic_loss=loss_fn(u1[:,:,:,0],u[:,:,:,0,0])+loss_fn(u2[:,:,:,0],u[:,:,:,0,1])

    du1_xx= (u1[:,2:] -2*u1[:,1:-1] +u1[:,:-2])/(dx**2)
    du1_yy= (u1[:,:,2:] -2*u1[:,:,1:-1] +u1[:,:,:-2])/(dx**2)
    du2_xx = (u2[:,2:] -2*u2[:,1:-1] +u2[:,:-2])/(dx**2)
    du2_yy = (u2[:,:,2:] -2*u2[:,:,1:-1] +u2[:,:,:-2])/(dx**2)
    du1_t = (u1[:,:,:,2:]-u1[:,:,:,:-2])/(2*dt)
    du2_t = (u2[:,:,:,2:]-u2[:,:,:,:-2])/(2*dt)
    eq1 = du1_t[:,1:-1,1:-1]-d1*(du1_xx[:,:,1:-1,1:-1]+du1_yy[:,1:-1,:,1:-1])-reaction_1(u1,u2)[:,1:-1,1:-1,1:-1]
    eq2 = du2_t[:,1:-1,1:-1]-d2*(du2_xx[:,:,1:-1,1:-1]+du2_yy[:,1:-1,:,1:-1])-reaction_2(u1,u2)[:,1:-1,1:-1,1:-1]
    f_loss = loss_fn(eq1,torch.zeros_like(eq1))+loss_fn(eq2,torch.zeros_like(eq2))

    return ic_loss, f_loss
    
def swe_2d_loss(pred, a, u, dx, dt):
    g=1.0
    h=pred[...,0:1]
    u1=pred[...,1:2]
    u2=pred[...,2:3]
    loss_fn = nn.MSELoss(reduction="mean")
    ic_loss=loss_fn(h[:,:,:,0],u[:,:,:,0])+ loss_fn(u1[:,:,:,0],torch.zeros_like(u1[:,:,:,0]))+ \
                loss_fn(u2[:,:,:,0],torch.zeros_like(u2[:,:,:,0]))
    dh_x = (h[:,2:]-h[:,:-2])/(2*dx)
    dh_y = (h[:,:,2:]-h[:,:,:-2])/(2*dx)
    dh_t = (h[:,:,:,2:]-h[:,:,:,:-2])/(2*dt)
    du1_x = (u1[:,2:]-u1[:,:-2])/(2*dx)
    du1_y = (u1[:,:,2:]-u1[:,:,:-2])/(2*dx)
    du1_t = (u1[:,:,:,2:]-u1[:,:,:,:-2])/(2*dt)
    du2_x = (u2[:,2:]-u2[:,:-2])/(2*dx)
    du2_y = (u2[:,:,2:]-u2[:,:,:-2])/(2*dx)
    du2_t = (u2[:,:,:,2:]-u2[:,:,:,:-2])/(2*dt)

    eq1 = dh_t[:,1:-1,1:-1] + dh_x[:,:,1:-1,1:-1] * u1[:,1:-1,1:-1,1:-1] + h[:,1:-1,1:-1,1:-1] * du1_x[:,:,1:-1,1:-1] + \
        dh_y[:,1:-1,:,1:-1] * u2[:,1:-1,1:-1,1:-1] + h[:,1:-1,1:-1,1:-1] * du2_y[:,1:-1,:,1:-1]
    eq2 = du1_t[:,1:-1,1:-1] + u1[:,1:-1,1:-1,1:-1] * du1_x[:,:,1:-1,1:-1] + u2[:,1:-1,1:-1,1:-1] * du1_y[:,1:-1,:,1:-1] + g * dh_x[:,:,1:-1,1:-1]
    eq3 = du2_t[:,1:-1,1:-1] + u1[:,1:-1,1:-1,1:-1] * du2_x[:,:,1:-1,1:-1] + u2[:,1:-1,1:-1,1:-1] * du2_y[:,1:-1,:,1:-1] + g * dh_y[:,1:-1,:,1:-1]

    f_loss = loss_fn(eq1,torch.zeros_like(eq1))+ loss_fn(eq2,torch.zeros_like(eq2))+ \
        loss_fn(eq3,torch.zeros_like(eq3))
    return ic_loss, f_loss

def CFD_2d_loss(pred, a, u, dx, dt):
    eta=0.1
    zeta=0.1
    gamma=5.0/3.0
    h = pred[..., 0:1]  # rho
    p = pred[..., 1:2]  # p
    u1 = pred[..., 2:3]  # vx
    u2 = pred[..., 3:4]  # vy
    E = p/(gamma - 1.) + 0.5 * h * (u1**2 + u2**2)
    Fx = u1 * (E + p)
    Fx = Fx
    Fy = u2 * (E + p)
    Fy = Fy
    loss_fn = nn.MSELoss(reduction="mean")
    ic_loss = loss_fn(h[...,0,:],u[...,0,0:1])+loss_fn(u1[...,0,:],u[...,0,1:2])+\
         loss_fn(u2[...,0,:],u[...,0,2:3])+loss_fn(p[...,0,:],u[...,0,3:4])
    # non conservative form
    dhu1_x = ((h*u1)[:,2:]-(h*u1)[:,:-2])/(2*dx)
    dhu2_y = ((h*u2)[:,:,2:]-(h*u2)[:,:,:-2])/(2*dx)
    dh_t = (h[:,:,:,2:]-h[:,:,:,:-2])/(2*dt)
    du1_x = (u1[:,2:]-u1[:,:-2])/(2*dx)
    du1_y = (u1[:,:,2:]-u1[:,:,:-2])/(2*dx)
    du1_t = (u1[:,:,:,2:]-u1[:,:,:,:-2])/(2*dt)
    du2_x = (u2[:,2:]-u2[:,:-2])/(2*dx)
    du2_y = (u2[:,:,2:]-u2[:,:,:-2])/(2*dx)
    du2_t = (u2[:,:,:,2:]-u2[:,:,:,:-2])/(2*dt)
    dp_x = (p[:,2:]-p[:,:-2])/(2*dx)
    dp_y = (p[:,:,2:]-p[:,:,:-2])/(2*dx)
    dFx_x = (Fx[:,2:]-Fx[:,:-2])/(2*dx)
    dFy_y = (Fy[:,:,2:]-Fy[:,:,:-2])/(2*dx)
    dE_t = (E[:,:,:,2:]-E[:,:,:,:-2])/(2*dt)

    du1_xx= (u1[:,2:]-2*u1[:,1:-1]+u1[:,:-2])/(dx**2)
    du1_yy= (u1[:,:,2:]-2*u1[:,:,1:-1]+u1[:,:,:-2])/(dx**2)
    du1_xy= (du1_x[:,:,2:]-du1_x[:,:,:-2])/dx
    du2_xx= (u2[:,2:]-2*u2[:,1:-1]+u2[:,:-2])/(dx**2)
    du2_yy= (u2[:,:,2:]-2*u2[:,:,1:-1]+u2[:,:,:-2])/(dx**2)
    du2_xy= (du2_x[:,:,2:]-du2_x[:,:,:-2])/dx
    eq1 = dh_t[:,1:-1,1:-1] + dhu1_x[:,:,1:-1,1:-1] + dhu2_y[:,1:-1,:,1:-1]
    eq2 = h[:,1:-1,1:-1,1:-1] * (du1_t[:,1:-1,1:-1] + u1[:,1:-1,1:-1,1:-1] * du1_x[:,:,1:-1,1:-1] + u2[:,1:-1,1:-1,1:-1] * du1_y[:,1:-1,:,1:-1]) + dp_x[:,:,1:-1,1:-1] - eta*(du1_xx[:,:,1:-1,1:-1]+du1_yy[:,1:-1,:,1:-1])-(zeta+eta/3.0)*(du1_xx[:,:,1:-1,1:-1]+du2_xy[:,:,:,1:-1])
    eq3 = h[:,1:-1,1:-1,1:-1] * (du2_t[:,1:-1,1:-1] + u1[:,1:-1,1:-1,1:-1] * du2_x[:,:,1:-1,1:-1] + u2[:,1:-1,1:-1,1:-1] * du2_y[:,1:-1,:,1:-1]) + dp_y[:,1:-1,:,1:-1] - eta*(du2_xx[:,:,1:-1,1:-1]+du2_yy[:,1:-1,:,1:-1])-(zeta+eta/3.0)*(du1_xy[:,:,:,1:-1]+du2_yy[:,1:-1,:,1:-1])
    eq4 = dE_t[:,1:-1,1:-1] + dFx_x[:,:,1:-1,1:-1] + dFy_y[:,1:-1,:,1:-1]

    f_loss= loss_fn(eq1,torch.zeros_like(eq1))+loss_fn(eq2,torch.zeros_like(eq2))+\
         loss_fn(eq3,torch.zeros_like(eq3))+loss_fn(eq4,torch.zeros_like(eq4))
    return ic_loss, f_loss
 

def maxwell_3d_loss(
    pred, a, u, dx, dt,
    eps=10.0, mu=1.0, c=1.0,
    init_steps=2,
    lambda_curl=1.0,
    lambda_div=1.0,
):
    """
    pred, u: [B, X, Y, Z, T, 6] with channels:
      0 Ex, 1 Ey, 2 Ez, 3 Hx, 4 Hy, 5 Hz
    dx: spatial step (assumed same for x,y,z)
    dt: time step
    """

    loss_fn = nn.MSELoss(reduction="mean")

    # --- Initial condition loss (use first init_steps timesteps) ---
    # If your "given input" is 2 steps and "pred" includes the whole trajectory,
    # this enforces those first 2 steps to match.
    ic_loss = loss_fn(pred[..., :init_steps, :], u[..., :init_steps, :])

    # Split channels: each is [B,X,Y,Z,T]
    Ex = pred[..., 0]
    Ey = pred[..., 1]
    Ez = pred[..., 2]
    Hx = pred[..., 3]
    Hy = pred[..., 4]
    Hz = pred[..., 5]

    # --- Spatial central differences (return shape [B, X-2, Y-2, Z-2, T]) ---
    def ddx(F):
        return (F[:, 2:, 1:-1, 1:-1, :] - F[:, :-2, 1:-1, 1:-1, :]) / (2.0 * dx)

    def ddy(F):
        return (F[:, 1:-1, 2:, 1:-1, :] - F[:, 1:-1, :-2, 1:-1, :]) / (2.0 * dx)

    def ddz(F):
        return (F[:, 1:-1, 1:-1, 2:, :] - F[:, 1:-1, 1:-1, :-2, :]) / (2.0 * dx)

    # --- Time central differences on spatial interior: [B, X-2, Y-2, Z-2, T-2] ---
    def ddt(F):
        Fi = F[:, 1:-1, 1:-1, 1:-1, :]  # [B, X-2, Y-2, Z-2, T]
        return (Fi[..., 2:] - Fi[..., :-2]) / (2.0 * dt)

    # Spatial derivs (keep full T), then slice time to 1:-1 to match ddt (T-2)
    dEx_dx = ddx(Ex)[..., 1:-1]
    dEx_dy = ddy(Ex)[..., 1:-1]
    dEx_dz = ddz(Ex)[..., 1:-1]

    dEy_dx = ddx(Ey)[..., 1:-1]
    dEy_dy = ddy(Ey)[..., 1:-1]
    dEy_dz = ddz(Ey)[..., 1:-1]

    dEz_dx = ddx(Ez)[..., 1:-1]
    dEz_dy = ddy(Ez)[..., 1:-1]
    dEz_dz = ddz(Ez)[..., 1:-1]

    dHx_dx = ddx(Hx)[..., 1:-1]
    dHx_dy = ddy(Hx)[..., 1:-1]
    dHx_dz = ddz(Hx)[..., 1:-1]

    dHy_dx = ddx(Hy)[..., 1:-1]
    dHy_dy = ddy(Hy)[..., 1:-1]
    dHy_dz = ddz(Hy)[..., 1:-1]

    dHz_dx = ddx(Hz)[..., 1:-1]
    dHz_dy = ddy(Hz)[..., 1:-1]
    dHz_dz = ddz(Hz)[..., 1:-1]

    # Time derivs
    dEx_dt = ddt(Ex)
    dEy_dt = ddt(Ey)
    dEz_dt = ddt(Ez)

    dHx_dt = ddt(Hx)
    dHy_dt = ddt(Hy)
    dHz_dt = ddt(Hz)

    # --- Curl(E) and Curl(H): [B, X-2, Y-2, Z-2, T-2] ---
    curlE_x = dEz_dy - dEy_dz
    curlE_y = dEx_dz - dEz_dx
    curlE_z = dEy_dx - dEx_dy

    curlH_x = dHz_dy - dHy_dz
    curlH_y = dHx_dz - dHz_dx
    curlH_z = dHy_dx - dHx_dy

    # --- Maxwell residuals ---
    # ∇×E + (mu/c) ∂H/∂t = 0
    r1x = curlE_x + (mu / c) * dHx_dt
    r1y = curlE_y + (mu / c) * dHy_dt
    r1z = curlE_z + (mu / c) * dHz_dt

    # ∇×H - (eps/c) ∂E/∂t = 0
    r2x = curlH_x - (eps / c) * dEx_dt
    r2y = curlH_y - (eps / c) * dEy_dt
    r2z = curlH_z - (eps / c) * dEz_dt

    curl_residual = (
        loss_fn(r1x, torch.zeros_like(r1x)) +
        loss_fn(r1y, torch.zeros_like(r1y)) +
        loss_fn(r1z, torch.zeros_like(r1z)) +
        loss_fn(r2x, torch.zeros_like(r2x)) +
        loss_fn(r2y, torch.zeros_like(r2y)) +
        loss_fn(r2z, torch.zeros_like(r2z))
    )

    # --- Divergence constraints ---
    divE = dEx_dx + dEy_dy + dEz_dz
    divH = dHx_dx + dHy_dy + dHz_dz

    div_residual = (
        loss_fn(divE, torch.zeros_like(divE)) +
        loss_fn(divH, torch.zeros_like(divH))
    )

    f_loss = lambda_curl * curl_residual + lambda_div * div_residual
    return ic_loss, f_loss


def Allen_Cahn_loss(pred, a, u, dx, dt):
    c1=0.0001
    c2=5.0
    loss_fn = nn.MSELoss(reduction="mean")
    #ic
    ic_loss=loss_fn(pred[:,:,0],u[:,:,0])
    #f_loss
    # pred: [bs,x,t,1]
    du_t=(pred[:,:,2:]-pred[:,:,:-2])/(2*dt)
    du_xx=(pred[:, 2:] -2*pred[:,1:-1] +pred[:, :-2]) / (dx**2)
    Df = du_t[:,1:-1]  - c1 * du_xx[:,:,1:-1] + c2 *( pred[:,1:-1,1:-1] ** 3 -  pred[:,1:-1,1:-1])
    f_loss=loss_fn(Df, torch.zeros_like(Df))
    return ic_loss, f_loss

def Cahn_Hilliard_loss(pred, a, u, dx, dt):
    gamma1=1.0e-6
    gamma2=0.01
    loss_fn = nn.MSELoss(reduction="mean")
    ic_loss=loss_fn(pred[:,:,0],u[:,:,0])

    du_t=(pred[:,:,2:]-pred[:,:,:-2])/(2*dt)
    du_xx=(pred[:, 2:] -2*pred[:,1:-1] +pred[:, :-2]) / (dx**2)
    h=gamma2*(pred[:,1:-1]**3-pred[:,1:-1])-gamma1*du_xx
    dh_xx=(h[:, 2:] -2*h[:,1:-1] +h[:, :-2]) / (dx**2)
    Df = du_t[:,2:-2]-dh_xx[:,:,1:-1]
    f_loss=loss_fn(Df, torch.zeros_like(Df))
    return ic_loss,f_loss

def burger_2d_loss(pred, a, u, dx, dt):
    v_coeff= 0.001
    loss_fn = nn.MSELoss(reduction="mean")
    ic_loss=loss_fn(pred[:,:,:,0],u[:,:,:,0])
    
    u1=pred[...,0:1]
    u2=pred[...,1:2]
    du1_t=(u1[:,:,:,2:]-u1[:,:,:,:-2])/(2*dt)
    du2_t=(u2[:,:,:,2:]-u2[:,:,:,:-2])/(2*dt)
    du1_x=(u1[:,2:]-u1[:,:-2])/(2*dx)
    du1_xx=(u1[:, 2:] -2*u1[:,1:-1] +u1[:, :-2]) / (dx**2)
    du1_y=(u1[:,:,2:]-u1[:,:,:-2])/(2*dx)
    du1_yy=(u1[:,:,2:] -2*u1[:,:,1:-1] +u1[:,:,:-2]) / (dx**2)
    du2_x=(u2[:,2:]-u2[:,:-2])/(2*dx)
    du2_xx=(u2[:, 2:] -2*u2[:,1:-1] +u2[:, :-2]) / (dx**2)
    du2_y=(u2[:,:,2:]-u2[:,:,:-2])/(2*dx)
    du2_yy=(u2[:,:,2:] -2*u2[:,:,1:-1] +u2[:,:,:-2]) / (dx**2)
    eq1= du1_t[:,1:-1,1:-1]+ u1[:,1:-1,1:-1,1:-1]*du1_x[:,:,1:-1,1:-1]+u2[:,1:-1,1:-1,1:-1]*du1_y[:,1:-1,:,1:-1]-v_coeff*(du1_xx[:,:,1:-1,1:-1]+du1_yy[:,1:-1,:,1:-1])
    eq2= du2_t[:,1:-1,1:-1]+ u1[:,1:-1,1:-1,1:-1]*du2_x[:,:,1:-1,1:-1]+u2[:,1:-1,1:-1,1:-1]*du2_y[:,1:-1,:,1:-1]-v_coeff*(du2_xx[:,:,1:-1,1:-1]+du2_yy[:,1:-1,:,1:-1])

    f_loss=loss_fn(eq1,torch.zeros_like(eq1))+loss_fn(eq2,torch.zeros_like(eq2))
    return ic_loss, f_loss

def Allen_Cahn_2d_loss(pred, a, u, dx, dt):
    c1=0.0001
    c2=1.0
    loss_fn = nn.MSELoss(reduction="mean")
    #ic
    ic_loss=loss_fn(pred[:,:,:,0],u[:,:,:,0])
    #f_loss
    # pred: [bs,x,y,t,1]

    du_t=(pred[:,:,:,2:]-pred[:,:,:,:-2])/(2*dt)
    du_xx=(pred[:, 2:] -2*pred[:,1:-1] +pred[:, :-2]) / (dx**2)
    du_yy=(pred[:,:,2:] -2*pred[:,:,1:-1] +pred[:,:,:-2]) / (dx**2)
    Df = du_t[:,1:-1,1:-1]  - c1 * (du_xx[:,:,1:-1,1:-1]+du_yy[:,1:-1,:,1:-1]) + c2 *( pred[:,1:-1,1:-1,1:-1] ** 3 -  pred[:,1:-1,1:-1,1:-1])
    f_loss=loss_fn(Df, torch.zeros_like(Df))
    return ic_loss, f_loss

def Black_Scholes_loss(pred, a, u, dx, dt, grid):
    r=0.05
    rho=0.4
    loss_fn = nn.MSELoss(reduction="mean")
    ic_loss=loss_fn(pred[:,:,:,0],u[:,:,:,0])

    du_x=(pred[:,2:]-pred[:,:-2])/(2*dx)
    du_y=(pred[:,:,2:]-pred[:,:,:-2])/(2*dx)
    du_t=(pred[:,:,:,2:]-pred[:,:,:,:-2])/(2*dt)
    du_xx=(pred[:, 2:] -2*pred[:,1:-1] +pred[:, :-2]) / (dx**2)
    du_yy=(pred[:,:,2:] -2*pred[:,:,1:-1] +pred[:,:,:-2]) / (dx**2)
    # breakpoint()
    Df=du_t[:,1:-1,1:-1] + 0.5*(rho**2 * grid[:,1:-1,1:-1,1:-1,0:1]**2*du_xx[:,:,1:-1,1:-1]+ grid[:,1:-1,1:-1,1:-1,1:2]**2*du_yy[:,1:-1,:,1:-1])  \
        - r*(pred[:,1:-1,1:-1,1:-1] - grid[:,1:-1,1:-1,1:-1,0:1]*du_x[:,:,1:-1,1:-1]- grid[:,1:-1,1:-1,1:-1,1:2]*du_y[:,1:-1,:,1:-1])
    f_loss=loss_fn(Df, torch.zeros_like(Df))
    return ic_loss, f_loss

def pde_loss(pred, a, u, scenario, reduced_resolution, reduced_resolution_t, grid=None):
    train_args = {}
    train_args["dx"]= reduced_resolution
    train_args["dt"]= reduced_resolution_t
    train_args["scenario"] = scenario
    if train_args["scenario"] == '1D_Burgers':
        return burger_1d_loss(pred,a,u,train_args["dx"],train_args["dt"])
    elif train_args["scenario"] == "1D_Advection":
        return adv_1d_loss(pred,a,u,train_args["dx"],train_args["dt"])
    elif train_args["scenario"] == "1D_diffusion_sorption":
        return diff_sorp_1d_loss(pred,a,u,train_args["dx"],train_args["dt"])
    elif train_args["scenario"] == "1D_diffusion_reaction":
        return diff_react_1d_loss(pred, a, u,train_args["dx"],train_args["dt"])
    elif train_args["scenario"] == "1D_compressible_NS":
        return CFD_1d_loss(pred, a, u,train_args["dx"],train_args["dt"])
    elif train_args["scenario"] == "2D_DarcyFlow":
        return darcy_loss(pred,a,u,train_args["dx"])
    elif train_args["scenario"] == "2D_diffusion_reaction":
        return diff_react_2d_loss(pred,a,u,train_args["dx"],train_args["dt"])
    elif train_args["scenario"] == "2D_shallow_water":
        return swe_2d_loss(pred,a,u,train_args["dx"],train_args["dt"])
    elif train_args["scenario"] == "2D_Compressible_NS":
        return CFD_2d_loss(pred,a,u,train_args["dx"],train_args["dt"])
    elif train_args["scenario"] == "1D_Allen_Cahn":
        return Allen_Cahn_loss(pred, a, u, train_args["dx"],train_args["dt"])
    elif train_args["scenario"] == "1D_Cahn_Hilliard":
        return Cahn_Hilliard_loss(pred, a, u, train_args["dx"],train_args["dt"])
    elif train_args["scenario"] == "2D_Burgers":
        return burger_2d_loss(pred, a, u, train_args["dx"],train_args["dt"])
    elif train_args["scenario"] == "2D_Allen-Cahn":
        return Allen_Cahn_2d_loss(pred, a, u, train_args["dx"],train_args["dt"])
    elif train_args["scenario"] == "2D_black-scholes":
        return Black_Scholes_loss(pred, a, u, train_args["dx"],train_args["dt"], grid)
    elif train_args["scenario"] == "3D_Maxwell":
        return maxwell_3d_loss(pred, a, u, train_args["dx"], train_args["dt"], eps=10.0, mu=1.0, c=1.0)

 
# lossmap={
#     '1D_Burgers':burger_1d_loss,
#     "1D_Advection":adv_1d_loss,
#     "1D_diffusion_sorption":diff_sorp_1d_loss,
#     "1D_diffusion_reaction":diff_react_1d_loss,
#     "1D_compressible_NS": CFD_1d_loss,
#     "2D_DarcyFlow":darcy_loss,
#     "2D_diffusion_reaction":diff_react_2d_loss,
#     "2D_shallow_water":swe_2d_loss,
#     "2D_Compressible_NS":CFD_2d_loss,
#     "1D_Allen_Cahn":Allen_Cahn_loss,
#     "1D_Cahn_Hilliard":Cahn_Hilliard_loss,
#     "2D_Burgers":burger_2d_loss
# }

# class Pdeloss:
#     def __init__(self, train_args):
#         super().__init__()
#         self.dx=train_args["dx"]
#         self.dt=train_args["dt"]
#         self.pdeloss=lossmap[train_args["scenario"]]
#     def __call__(self, pred, a, u):
#         return self.pdeloss(pred,a,u,self.dx,self.dt)
