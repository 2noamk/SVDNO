import os
import sys
from pathlib import Path
import time
import torch
import scipy.io
import numpy as np
import pandas as pd
import torch.nn.functional as F
import matplotlib.pyplot as plt
from svd3d import SVD3d, MLP3D
from stu1d_mlp import STU1d
from stu2d_mlp import STU2d
from stu3d_mlp_vars import STU3d


from timeit import default_timer

from utils import LpLoss, MaxError

def export_hilbert_coeffs(model):
    coeffs = {}
    for name, p in model.named_parameters():
        if "Theta" in name:   # matches STU layer param name
            coeffs[name] = p.detach().cpu()
    return coeffs

def set_excel_path(data_name, model_name='svd', mno=False, no_orth=False):
    result_root = Path(__file__).resolve().parent / 'results'
    if mno:
        excel_path = str(result_root / f"{data_name}_mno_log.xlsx")
    elif no_orth:
        excel_path = str(result_root / f"{data_name}_no_orth_log.xlsx")
    else:
        excel_path = str(result_root / f"{data_name}_{model_name}_log.xlsx")
    return excel_path
        
def already_ran(
    excel_path,
    num_eigenfunc,
    H,
    N_H,
    lifting_dim,
    learning_rate,
    loss_type,
    mlp_type):
    """
    Return True if an identical run (same hyper-parameters) already appears
    in the Excel log; False otherwise.
    """
    if not os.path.exists(excel_path):
        return False

    cols = ["num_eigenfunc", "H", "N_H",
            "lifting_dim", "learning_rate", "loss_type", "mlp_type"]
    df = pd.read_excel(excel_path, usecols=cols)

    mask = (
        (df["num_eigenfunc"] == num_eigenfunc) &
        (df["H"] == H) &
        (df["N_H"] == N_H) &
        (df["lifting_dim"] == lifting_dim) &
        np.isclose(df["learning_rate"], learning_rate, atol=1e-8) &
        (df["loss_type"] == loss_type) &
        (df["mlp_type"] == mlp_type)
    )
    return mask.any()

def save_to_excel(data_name, num_eigenfunc, H, N_H, lifting_dim, learning_rate, loss_type, 
                  random_seed, max_retries=500, wait_seconds=2, last_test_loss=0, 
                  last_test_orn=0, test_lm=0, gamma=0, step_size=0, mlp_type=None, mno=False, no_orth=False, model_name='svd'):
    
    excel_path = set_excel_path(data_name=data_name, model_name=model_name, mno=mno, no_orth=no_orth)
   
    log_data = {
        "num_eigenfunc": [num_eigenfunc],
        "H": [H],
        "N_H": [N_H],
        "lifting_dim": [lifting_dim],
        "learning_rate": [learning_rate],
        "loss_type": [loss_type],
        "random_seed": [random_seed],
        "last_test_loss": [last_test_loss], 
        "last_test_orn": [last_test_orn],
        "l_max_error": [test_lm],
        "gamma": [gamma], 
        "step_size": [step_size],
        "mlp_type": [mlp_type],
    }

    df_new = pd.DataFrame(log_data)

    if os.path.exists(excel_path):
        df_existing = pd.read_excel(excel_path)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_combined = df_new

    for attempt in range(max_retries):
        try:
            df_combined.to_excel(excel_path, index=False)
            print(f"Saved to {excel_path}")
            break
        except PermissionError:
            if attempt < max_retries - 1:
                print(f"Excel file is in use. Retrying in {wait_seconds} seconds... ({attempt+1}/{max_retries})")
                time.sleep(wait_seconds)
            else:
                print(f"Failed to save to {excel_path} after {max_retries} retries.")



def _rel_l2(pred, target, myloss):
    # myloss expects (B, -1) typically
    B = pred.shape[0]
    return myloss(pred.reshape(B, -1), target.reshape(B, -1)).item()

def boundary_interior_l2_rel(pred, target, myloss, b=3):
    """
    pred/target: shape (B, *spatial, C)  where spatial is 1D/2D/3D
                 e.g. (B,N,C), (B,H,W,C), (B,D,H,W,C)
    b: boundary thickness in grid points
    """
    assert pred.shape == target.shape, "pred and target must have same shape"
    assert pred.dim() >= 3, "expected at least (B, spatial..., C)"
    B = pred.shape[0]
    C = pred.shape[-1]
    spatial_shape = pred.shape[1:-1]
    nd = len(spatial_shape)

    # Clamp b to each spatial dimension
    b_eff = []
    for s in spatial_shape:
        b_eff.append(min(b, s // 2))
    # if any dim is too small, boundary might cover whole domain
    # that's okay; interior mask may be empty.

    device = pred.device
    # Build boolean mask over spatial dims: True = boundary
    # Start with all False, then mark boundary slabs along each axis.
    boundary_mask = torch.zeros(spatial_shape, dtype=torch.bool, device=device)

    # Mark boundary for each axis: indices < b or >= s-b
    for axis, (s, bb) in enumerate(zip(spatial_shape, b_eff)):
        if bb == 0:
            continue
        # Create slicers for low and high boundary slabs
        low = [slice(None)] * nd
        high = [slice(None)] * nd

        low[axis] = slice(0, bb)
        high[axis] = slice(s - bb, s)

        boundary_mask[tuple(low)] = True
        boundary_mask[tuple(high)] = True

    interior_mask = ~boundary_mask

    # Flatten spatial dims so we can index points easily
    # pred_flat: (B, P, C) where P = prod(spatial_shape)
    P = int(torch.tensor(spatial_shape).prod().item())
    pred_flat = pred.reshape(B, P, C)
    tgt_flat  = target.reshape(B, P, C)

    boundary_idx = boundary_mask.reshape(P)
    interior_idx = interior_mask.reshape(P)

    # Handle edge case: interior could be empty if b is huge
    out = {"l2_rel_full": _rel_l2(pred, target, myloss)}

    if boundary_idx.any():
        out["l2_rel_boundary"] = _rel_l2(pred_flat[:, boundary_idx, :], tgt_flat[:, boundary_idx, :], myloss)
    else:
        out["l2_rel_boundary"] = float("nan")

    if interior_idx.any():
        out["l2_rel_interior"] = _rel_l2(pred_flat[:, interior_idx, :], tgt_flat[:, interior_idx, :], myloss)
    else:
        out["l2_rel_interior"] = float("nan")

    return out

def train_and_test(model, train_loader, test_loader, 
                   ntrain, ntest, epochs, batch_size,
                   learning_rate, step_size, gamma, grid_size, in_dim=1, out_dim=0, num_vars=0,
                   loss_type='l2', y_normalizer=None, mno=False, no_orth=False,
                   plot=False, save_model=False, data_name="", boundary_loss=False, device='cuda'):
    

        
    """ Training and testing """
    # optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-6)    
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations)
    
    if mno: orn_loss_weight = 0.5
    elif no_orth: orn_loss_weight = 0.0
    else: orn_loss_weight = 1.0
        
    
    if loss_type not in ('l2', 'mse'):
        raise ValueError('Supported losses are l2 and mse; unsupported losses must not silently skip backward')
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    myloss = LpLoss(size_average=False)


    if y_normalizer != None: y_normalizer.cuda()

    train_loss = torch.zeros(epochs)
    test_loss = torch.zeros(epochs)
    test_lm_loss = torch.zeros(epochs)

    for ep in range(epochs):
        model.train()
        t1 = default_timer()
        train_mse = 0
        train_l2 = 0
        train_orn = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            """ x = batch, grid_size, 'in_dim', y = batch, grid_size, 'out_dim' """
            batch_size = y.shape[0]
            optimizer.zero_grad()
            
            model_output = model(x) 
            if isinstance(model_output, (list, tuple)) and len(model_output) == 3:
                orn_loss = True
                out, gramm_phi, gramm_psi = model_output  
            else: 
                orn_loss = False
                out = model_output
            
            # print(f"num_vars {num_vars}, out_dim {out_dim}, grid_size {grid_size}")
            if out_dim and (num_vars == 0):
                if isinstance(grid_size, int):
                    out = out.reshape(batch_size, grid_size, out_dim)
                else:
                    out = out.reshape(batch_size, *grid_size, out_dim)
            elif out_dim and num_vars:
                if isinstance(grid_size, int):
                    out = out.reshape(batch_size, grid_size, out_dim, num_vars)
                else:
                    out = out.reshape(batch_size, *grid_size, out_dim, num_vars)
            else:
                if isinstance(grid_size, int):
                    out = out.reshape(batch_size, grid_size)
                else:
                    out = out.reshape(batch_size, *grid_size)
            if out_dim == 1:
                out = out.squeeze(-1)    
            """ out = batch, grid_size, 'out_dim'   gramm_phi, gramm_psi = batch_size, num_eig, num_eig """
              
            if y_normalizer != None: out = y_normalizer.decode(out)
            if y_normalizer != None: y = y_normalizer.decode(y)

            bs = out.shape[0]
            mse = F.mse_loss(out.view(bs, -1), y.view(bs, -1))
            l2 = myloss(out.view(bs, -1), y.view(bs, -1))

            if orn_loss:
                uni = torch.eye(gramm_phi.size()[1]).to(device)
                # gramm_phi = batch, num_eig, num_eig
                orn_phi = torch.mean(((gramm_phi.to(device) - uni).flatten())**2)
                orn_psi = torch.mean(((gramm_psi.to(device) - uni).flatten())**2)
                orn_s = orn_phi + orn_psi
            else: 
                orn_s = 0
                
            if loss_type == 'l2':
                l2_orn = l2 + orn_loss_weight * orn_s
                l2_orn.backward()
            elif loss_type == 'mse':
                mse_orn = mse + orn_loss_weight * orn_s
                mse_orn.backward()

            optimizer.step()
            train_mse += mse.item()
            train_l2 += l2.item()
            # train_orn += orn_s.item()
            if isinstance(orn_s, torch.Tensor):
                train_orn += orn_s.item()
            else:
                train_orn += float(orn_s)

         
        # print(f"Train: x shape: {x.shape}, y shape: {y.shape}, out shape: {out.shape}")
         
        scheduler.step() # !!!  
        
        model.eval()
        test_l2 = 0.0
        test_orn = 0.0
        test_lm = 0.0
    
        if boundary_loss:
            test_boundary_loss = 0.0
            test_interior_loss = 0.0
        
        all_preds = []
        all_truth = []
        
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                batch_size = y.shape[0]
                
                model_output = model(x)
                if isinstance(model_output, (list, tuple)) and len(model_output) == 3:
                    orn_loss = True
                    out, gramm_phi, gramm_psi = model_output  
                else: 
                    orn_loss = False
                    out = model_output
                
                if out_dim and (num_vars == 0):
                    if isinstance(grid_size, int):
                        out = out.reshape(batch_size, -1, out_dim)
                    else:
                        out = out.reshape(batch_size, *grid_size, out_dim)
                elif out_dim and num_vars:
                    if isinstance(grid_size, int):
                        out = out.reshape(batch_size, grid_size, out_dim, num_vars)
                    else:
                        out = out.reshape(batch_size, *grid_size, out_dim, num_vars)
                else:
                    if isinstance(grid_size, int):
                        out = out.reshape(batch_size, grid_size)
                    else:
                        out = out.reshape(batch_size, *grid_size)
                        
                if out_dim == 1:
                    out = out.squeeze(-1)    
                if y_normalizer != None: out = y_normalizer.decode(out)
                
                bs = out.shape[0]
                
                out_flat = out.view(bs, -1).cpu().numpy()
                y_flat   = y.view(bs, -1).cpu().numpy()
                
                all_preds.append(out_flat)
                all_truth.append(y_flat)
                
                tl2 = myloss(out.view(bs, -1), y.view(bs, -1)).item()
                test_l2 += tl2
                
                lm = MaxError(out.view(bs, -1), y.view(bs, -1)).item()
                test_lm += lm
                
                if orn_loss:
                    uni = torch.eye(gramm_phi.size()[1]).to(device)
                    orn_phi = torch.mean(((gramm_phi.to(device) - uni).flatten())**2)
                    orn_psi = torch.mean(((gramm_psi.to(device) - uni).flatten())**2)
                    orn_s = orn_phi + orn_psi
                else: 
                    orn_s = 0
                
                if isinstance(orn_s, torch.Tensor):
                    test_orn += orn_s.item()
                else:
                    test_orn += float(orn_s)
                
                if out.dim() == 2:   # (B, N) -> treat as (B, N, 1)
                    pred3 = out.unsqueeze(-1)
                    tgt3  = y.unsqueeze(-1)
                else:
                    pred3 = out
                    tgt3  = y

                if boundary_loss:
                    metrics = boundary_interior_l2_rel(pred3, tgt3, myloss, b=max(1, int(min(pred3.shape[1:-1]) * .1)))
                    test_boundary_loss += metrics["l2_rel_boundary"] 
                    test_interior_loss += metrics["l2_rel_interior"]    

            # print(f"Test: x shape: {x.shape}, y shape: {y.shape}, out shape: {out.shape}")
         
        
        train_mse /= len(train_loader)
        train_l2 /= ntrain
        train_orn /= ntrain
        test_l2 /= ntest
        test_orn /= ntest
        test_lm /= ntest
        
        if boundary_loss:
            test_boundary_loss /= ntest
            test_interior_loss /= ntest
        
        train_loss[ep] = train_l2
        test_loss[ep] = test_l2
        test_lm_loss[ep] = test_lm
        
        t2 = default_timer()
        
        if boundary_loss:
            print('Epoch-{}, Time-{:0.4f}, Train-MSE-{:0.4f}, Train-orn-{:0.4f}, Train-L2-{:0.4f}, Test-orn-{:0.4f}, Test-L2-{:0.10f}, Test-Lm-{:0.10f}, test_boundary_loss-{:0.10f}, test_interior_loss-{:0.10f}'
                .format(ep, t2-t1, train_mse, train_orn, train_l2, test_orn, test_l2, test_lm, test_boundary_loss, test_interior_loss))
        else:
            print('Epoch-{}, Time-{:0.4f}, Train-MSE-{:0.4f}, Train-orn-{:0.4f}, Train-L2-{:0.4f}, Test-orn-{:0.4f}, Test-L2-{:0.10f}, Test-Lm-{:0.10f}'
                .format(ep, t2-t1, train_mse, train_orn, train_l2, test_orn, test_l2, test_lm))
        
        last_test_loss = test_l2
        last_test_orn = test_orn
        last_test_lm = test_lm
        

        y_pred = np.concatenate(all_preds, axis=0).ravel()
        y_true = np.concatenate(all_truth, axis=0).ravel()
                
    if plot:
        # 1) plot training vs. test L2 curves
        plt.figure()
        plt.plot(range(1, epochs+1), train_loss.cpu().numpy(), label='Train L2')
        plt.plot(range(1, epochs+1), test_loss.cpu().numpy(),  label='Test L2')
        plt.xlabel('Epoch')
        plt.ylabel('Relative $L_2$ Error')
        plt.title('Training and Test Curves')
        plt.legend()
        
        # Force integer-only epoch ticks:
        from matplotlib.ticker import MaxNLocator
        ax = plt.gca()
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.tight_layout()
        plt.savefig(f'/u/noamkoren/SVDNO/results/{data_name}_l2_training_curves.png', dpi=300)
        plt.close()
        print(f"Saved learning curves to '/SVDNO/results/{data_name}_l2_training_curves.png'")

        start, end = 0, 10000
        plt.figure()
        plt.plot(range(start, end), y_true[start:end], label='Ground truth', color='orange', alpha=0.3)
        plt.plot(range(start, end), y_pred[start:end], label='Prediction',   color='blue', alpha=0.3)
        plt.xlabel('Sample index')
        plt.ylabel('Value')
        plt.legend()
        plt.title(f'Zoom: samples {start}–{end}')
        plt.tight_layout()
        plt.savefig(f'/u/noamkoren/SVDNO/results/{data_name}_prediction_vs_truth.png', dpi=300)
        plt.close()
        print(f"Saved scatter plot to 'SVDNO/results/{data_name}_prediction_vs_truth.png'")

    return last_test_loss, last_test_orn, last_test_lm


def build_and_train_model(data_name, model_class, x_test, y_test, train_loader, test_loader, 
                ntrain, ntest, num_eigenfunc, H, N_H, lifting_dim, epochs, batch_size,
                learning_rate, step_size, gamma, grid_size, in_channel, grid_range, mlp_type, kernel_layers=4, in_dim=1, out_dim=0, num_vars=0, device='cuda',
                loss_type='l2', y_normalizer=None, random_seed=0, plot=True, mno=False, no_orth=False, model_name='svd', boundary_loss=False):
    # if not no_random_seedturn

    if model_class == SVD3d:
        model = model_class(
            in_channel=in_channel,
            num_eigenfunc=num_eigenfunc, 
            H=H, 
            N_H=N_H, 
            lifting_dim=lifting_dim,
            grid_range=grid_range,
            grid_size=grid_size,
            out_dim=out_dim,
            # mlp_type=mlp_type,
            kernel_layers=kernel_layers,
            device=device,
            num_vars=num_vars
            ).to(device)
    else:
        model = model_class(
            in_channel=in_channel,
            num_eigenfunc=num_eigenfunc, 
            H=H, 
            N_H=N_H, 
            lifting_dim=lifting_dim,
            grid_range=grid_range,
            grid_size=grid_size,
            out_dim=out_dim,
            mlp_type=mlp_type,
            kernel_layers=kernel_layers,
            device=device
            ).to(device)
        
    # Count model parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n==== Model Parameter Count ====")
    print(f"Total trainable parameters: {num_params:,}\n")

    last_test_loss, last_test_orn, test_lm = train_and_test(
        model=model, 
        train_loader=train_loader,
        test_loader=test_loader, 
        ntrain=ntrain, 
        ntest=ntest, 
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        step_size=step_size, 
        gamma=gamma, 
        in_dim=in_dim,
        out_dim=out_dim,
        num_vars=num_vars,
        loss_type=loss_type,
        y_normalizer=y_normalizer,
        grid_size=grid_size,
        mno=mno, 
        no_orth=no_orth,
        plot=plot,
        data_name=data_name,
        boundary_loss=boundary_loss,
        device=device,
        )

    # save_to_excel(
    #     data_name=data_name, 
    #     num_eigenfunc=num_eigenfunc, 
    #     H=H, 
    #     N_H=N_H, 
    #     lifting_dim=lifting_dim, 
    #     learning_rate=learning_rate, 
    #     loss_type=loss_type,
    #     random_seed=random_seed,
    #     last_test_loss=last_test_loss, 
    #     last_test_orn=last_test_orn,
    #     test_lm=test_lm,
    #     step_size=step_size, 
    #     gamma=gamma, 
    #     mlp_type=mlp_type,
    #     mno=mno, 
    #     no_orth=no_orth,
    #     model_name=model_name,
    #     )

    if model_class in [STU1d, STU2d, STU3d]:
        coeffs = export_hilbert_coeffs(model)
        os.makedirs("coeffs", exist_ok=True)
        torch.save(coeffs, f"coeffs/{data_name}_L{num_eigenfunc}_d{lifting_dim}_seed{random_seed}.pt")
    torch.cuda.empty_cache()
    
    return  

def grid_search_tune_model(data_name, model_class, x_test, y_test, train_loader, test_loader, 
                   ntrain, ntest, epochs, batch_size,
                   learning_rate, step_size, gamma, grid_size, in_channel, grid_range, in_dim=1, out_dim=0, device='cuda',
                   loss_type='l2', y_normalizer=None, num_eigenfunc_r1=3, num_eigenfunc_r2=10, 
                   N_H_r1=2, N_H_r2=8, H_r1=5, H_r2=9, lifting_dim_r1=5, lifting_dim_r2=9,
                   plot=False, save_model=False, random_seed=0):
    """
    Fine-tune the model with the given parameters.
    """
    # for learning_rate in [0.001, 0.01, 0.0001]:
    for loss_type in ['l2']:
        for num_eigenfunc in range(num_eigenfunc_r1, num_eigenfunc_r2):
            for H in range(H_r1, H_r2):
                H = 2 ** H
                for N_H in range(N_H_r1, N_H_r2):
                    for lifting_dim in range(lifting_dim_r1, lifting_dim_r2):
                        N_H = 2 ** N_H
                        build_and_train_model(
                            data_name=data_name, 
                            model_class=model_class, train_loader=train_loader, test_loader=test_loader, 
                            ntrain=ntrain, ntest=ntest, num_eigenfunc=num_eigenfunc, H=H, N_H=N_H, lifting_dim=lifting_dim, 
                            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, step_size=step_size, 
                            gamma=gamma, grid_size=grid_size, in_channel=in_channel, grid_range=grid_range, in_dim=in_dim, out_dim=out_dim, device=device,
                            loss_type=loss_type, y_normalizer=y_normalizer, random_seed=random_seed)
                    return
