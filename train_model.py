import os
import sys
import time
import torch
import scipy.io
import numpy as np
import pandas as pd
import torch.nn.functional as F
import matplotlib.pyplot as plt

from timeit import default_timer

sys.path.append('/home/noam.koren/multiTS/PDE/neural_operator/svd_op/')
from utils import LpLoss


def set_excel_path(data_name, mno=False, no_orth=False):
    if mno:
        excel_path = f"/u/noamkoren/SVDNO/results/{data_name}_mno_log.xlsx"
    elif no_orth:
        excel_path = f"/u/noamkoren/SVDNO/results/{data_name}_no_orth_log.xlsx"
    else:
        excel_path = f"/u/noamkoren/SVDNO/results/{data_name}_svd_log.xlsx"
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
                  test_e, test_orn, random_seed, max_retries=500, wait_seconds=2, last_test_loss=0, 
                  last_test_orn=0, gamma=0, step_size=0, mlp_type=None, mno=False, no_orth=False):
    
    excel_path = set_excel_path(data_name=data_name, mno=mno, no_orth=no_orth)
   
    log_data = {
        "num_eigenfunc": [num_eigenfunc],
        "H": [H],
        "N_H": [N_H],
        "lifting_dim": [lifting_dim],
        "learning_rate": [learning_rate],
        "loss_type": [loss_type],
        "Mean Error (%)": [10000],#[100 * torch.mean(test_e).item()],
        "ORN Error (%)": [10000],#[100 * torch.mean(test_orn).item()],
        "random_seed": [random_seed],
        "last_test_loss": [last_test_loss], 
        "last_test_orn": [last_test_orn],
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

def train_and_test(model, x_test, y_test, train_loader, test_loader, 
                   ntrain, ntest, epochs, batch_size,
                   learning_rate, step_size, gamma, grid_size, in_dim=1, out_dim=0,
                   loss_type='l2', y_normalizer=None, mno=False, no_orth=False,
                   plot=False, save_model=False, device='cuda'):
    

        
    """ Training and testing """
    # optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-6)    
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations)
    
    if mno: orn_loss_weight = 0.5
    elif no_orth: orn_loss_weight = 0.0
    else: orn_loss_weight = 1.0
        
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    myloss = LpLoss(size_average=False)


    if y_normalizer != None: y_normalizer.cuda()

    train_loss = torch.zeros(epochs)
    test_loss = torch.zeros(epochs)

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
            if len(model_output) == 3:
                orn_loss = True
                out, gramm_phi, gramm_psi = model_output  
            else: 
                orn_loss = False
                out = model_output
            
            if out_dim:
                if isinstance(grid_size, int):
                    out = out.reshape(batch_size, grid_size, out_dim)
                else:
                    out = out.reshape(batch_size, *grid_size, out_dim)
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
            train_orn += orn_s.item()
         
         
        scheduler.step() # !!!  
        
        model.eval()
        test_l2 = 0.0
        test_orn = 0.0
        
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                batch_size = y.shape[0]
                
                model_output = model(x)
                if len(model_output) == 3:
                    orn_loss = True
                    out, gramm_phi, gramm_psi = model_output  
                else: 
                    orn_loss = False
                    out = model_output

                if out_dim:
                    if isinstance(grid_size, int):
                        out = out.reshape(batch_size, grid_size, out_dim)
                    else:
                        out = out.reshape(batch_size, *grid_size, out_dim)
                else:
                    if isinstance(grid_size, int):
                        out = out.reshape(batch_size, grid_size)
                    else:
                        out = out.reshape(batch_size, *grid_size)
                if out_dim == 1:
                    out = out.squeeze(-1)    
                if y_normalizer != None: out = y_normalizer.decode(out)
                
                bs = out.shape[0]
                tl2 = myloss(out.view(bs, -1), y.view(bs, -1)).item()
                test_l2 += tl2
                
                if orn_loss:
                    uni = torch.eye(gramm_phi.size()[1]).to(device)
                    orn_phi = torch.mean(((gramm_phi.to(device) - uni).flatten())**2)
                    orn_psi = torch.mean(((gramm_psi.to(device) - uni).flatten())**2)
                    orn_s = orn_phi + orn_psi
                else: 
                    orn_s = 0
                
                
                
                test_orn += orn_s.item()
    
        
        train_mse /= len(train_loader)
        train_l2 /= ntrain
        train_orn /= ntrain
        test_l2 /= ntest
        test_orn /= ntest
        
        train_loss[ep] = train_l2
        test_loss[ep] = test_l2

        t2 = default_timer()
        print('Epoch-{}, Time-{:0.4f}, Train-MSE-{:0.4f}, Train-orn-{:0.4f}, Train-L2-{:0.4f}, Test-orn-{:0.4f}, Test-L2-{:0.4f}'
            .format(ep, t2-t1, train_mse, train_orn, train_l2, test_orn, test_l2))
        last_test_loss = test_l2
        last_test_orn = test_orn

    return 100000, 100000, last_test_loss, last_test_orn

    """ Prediction """
    pred = []
    test_e = []
    test_mse = []
    test_orn = []
    batch_size = 1
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=1, shuffle=False)
    with torch.no_grad():
        
        index = 0
        for x, y in test_loader:
            # if index > 79: print(-2, index)
            test_l2 = 0 
            x, y = x.to(device), y.to(device)
            # if index > 79: print(-1, index)

            out, gramm_phi, gramm_psi = model(x)
            # if index > 79: print(0, index)
            if out_dim:
                if isinstance(grid_size, int):
                    out = out.reshape(batch_size, grid_size, out_dim)
                else:
                    out = out.reshape(batch_size, *grid_size, out_dim)
            else:
                if isinstance(grid_size, int):
                    out = out.reshape(batch_size, grid_size)
                else:
                    out = out.reshape(batch_size, *grid_size)
            if out_dim == 1:
                out = out.squeeze(-1)    
            
            # if index > 79: print(1, index)
            if y_normalizer != None: out = y_normalizer.decode(out)            
            
            # if index > 79: print(2, index)
            bs = out.shape[0]
            # if index > 79: print(3, index)
            test_l2 = myloss(out.view(bs, -1), y.view(bs, -1)).item()
            # if index > 79: print(4, index)
            mse = torch.mean(torch.square(out.view(bs, -1) -y.view(bs, -1)))

            # if index > 79: print(5, index)
            
            uni = torch.eye(gramm_phi.size()[1]).to(device)
            # if index > 79: print(6, index)
            orn_phi = torch.mean(((gramm_phi.to(device) - uni).flatten())**2)
            # if index > 79: print(7, index)
            orn_psi = torch.mean(((gramm_psi.to(device) - uni).flatten())**2)
            # if index > 79: print(8, index)
            orn_s = orn_phi + orn_psi
            
            # if index > 79: print(9, index)
            test_orn.append(orn_s)

            # if index > 79: print(10, index)
            test_e.append(test_l2)
            test_mse.append( mse )
            # if index > 79: print(11,index)
            pred.append(out)
            # if index > 79: print(12,index)
            print("Batch-{}, Test-loss-{:0.6f}, Test-orn-{:0.6f}".format(index, test_l2, test_orn[-1]))
            if index == 79:
                last_test_loss = test_l2
                last_test_orn = test_orn[-1]
            index += 1
   

    
    pred = torch.cat((pred))
    test_e = torch.tensor((test_e)) 
    test_orn = torch.tensor((test_orn))  
    test_mse = torch.tensor((test_mse))

    
    mean_test_e = 100 * torch.mean(test_e)
    mean_test_orn = torch.mean(test_orn)
    mean_test_mse = 100*torch.mean(test_mse)

    print('Mean Error:', mean_test_e.numpy())
    print('Orn Error:', mean_test_orn.numpy())
    print('MSE Error:', mean_test_mse.numpy())



    """ Plotting """  
    if plot:
        plt.rcParams['font.size'] = 14
        plt.rcParams['mathtext.fontset'] = 'dejavuserif'

        colormap = plt.cm.jet  
        colors = [colormap(i) for i in np.linspace(0, 1, 5)]
        figure7 = plt.figure(figsize=(10, 5), dpi=300)
        index = 0
        for i in range(y_test.shape[0]):
            if i % 20 == 1:
                plt.plot(y_test[i, :].cpu().numpy(), color=colors[index], label='Actual')
                plt.plot(pred[i, :].cpu().numpy(), '--', color=colors[index], label='Prediction')
                index += 1

        plt.legend(ncol=5, loc=3, borderaxespad=0.1, columnspacing=0.75, handletextpad=0.25)
        plt.grid(True, alpha=0.35)
        plt.ylim([-1, 1])
        plt.margins(0)
        plt.xlabel('Space ($x$)')
        plt.ylabel('$u$($x$)')
        plt.title('Mean Error: {:0.4f}%'.format(100 * torch.mean(test_e).numpy()), fontweight='bold')

        # Save the figure instead of displaying it
        plt.savefig("/home/noam.koren/multiTS/PDE/neural_operator/Mercer-Neural-Operator-master/plots/burgers/plot.png", dpi=300, bbox_inches='tight')

        # Optionally, close the figure to free up memory
        plt.close(figure7)


    """
    For saving the trained model and prediction data
    """
    if save_model:
        torch.save(model, 'home/noam.koren/multiTS/PDE/neural_operator/Mercer-Neural-Operator-master/models/burgers_v2p1')
        scipy.io.savemat(
            'home/noam.koren/multiTS/PDE/neural_operator/Mercer-Neural-Operator-master/results/mno_results_burgers_v2p1.mat', 
            mdict={'x_test':x_test.cpu().numpy(),
                'y_test':y_test.cpu().numpy(),
                'pred':pred.cpu().numpy(),  
                'test_e':test_e.cpu().numpy()}
            )


    return mean_test_e, mean_test_orn, last_test_loss, last_test_orn

def build_and_train_model(data_name, model_class, x_test, y_test, train_loader, test_loader, 
                ntrain, ntest, num_eigenfunc, H, N_H, lifting_dim, epochs, batch_size,
                learning_rate, step_size, gamma, grid_size, in_channel, grid_range, mlp_type, in_dim=1, out_dim=0, device='cuda',
                loss_type='l2', y_normalizer=None, random_seed=0, mno=False, no_orth=False):
    # if not no_orth:
    #     if already_ran(
    #         excel_path = set_excel_path(data_name=data_name, mno=mno, no_orth=no_orth),
    #         num_eigenfunc=num_eigenfunc,
    #         H=H,
    #         N_H=N_H,
    #         lifting_dim=lifting_dim,
    #         learning_rate=learning_rate,
    #         loss_type=loss_type,
    #         mlp_type=mlp_type):
    #         print(
    #             f"Configuration already executed:\n"
    #             f"Exiting without training."
    #         )
    #         return
    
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
        device=device
        ).to(device)
        
    test_e, test_orn, last_test_loss, last_test_orn = train_and_test(
        model=model, 
        x_test=x_test,
        y_test=y_test,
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
        loss_type=loss_type,
        y_normalizer=y_normalizer,
        grid_size=grid_size,
        mno=mno, 
        no_orth=no_orth,
        device=device,
        )

    save_to_excel(
        data_name=data_name, 
        num_eigenfunc=num_eigenfunc, 
        H=H, 
        N_H=N_H, 
        lifting_dim=lifting_dim, 
        learning_rate=learning_rate, 
        loss_type=loss_type, 
        test_e=test_e, 
        test_orn=test_orn,
        random_seed=random_seed,
        last_test_loss=last_test_loss, 
        last_test_orn=last_test_orn,
        step_size=step_size, 
        gamma=gamma, 
        mlp_type=mlp_type,
        mno=mno, 
        no_orth=no_orth,
        )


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
                            model_class=model_class, 
                            x_test=x_test, y_test=y_test, train_loader=train_loader, test_loader=test_loader, 
                            ntrain=ntrain, ntest=ntest, num_eigenfunc=num_eigenfunc, H=H, N_H=N_H, lifting_dim=lifting_dim, 
                            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, step_size=step_size, 
                            gamma=gamma, grid_size=grid_size, in_channel=in_channel, grid_range=grid_range, in_dim=in_dim, out_dim=out_dim, device=device,
                            loss_type=loss_type, y_normalizer=y_normalizer, random_seed=random_seed)
                    return 