from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

import time
import os
import json
import pathlib
from tqdm import tqdm


import seaborn as sb

from torch.utils.tensorboard import SummaryWriter


import argparse

import warnings
warnings.filterwarnings('ignore')

import sys
from pathlib import Path


curr_dir = Path(__file__).resolve()
root_dir = curr_dir.parents[2]

if str(root_dir) not in sys.path:
    sys.path.insert(0,str(root_dir))

# def load_config():
#
# #     seq_len = args.seq_len
# #     epochs = args.training_epoch
# #     timesteps = args.timesteps
# #     batch_size = args.batch_size
# #     latent_dim = args.hidden_dim
# #     num_layers = args.num_of_layers
# #     n_heads = args.n_head    
# #     dataset_name = args.dataset_name
# #     beta_schedule = args.beta_schedule
# #     objective = args.objective
# # return args
#
# def load_args():
#     parser = argparse.ArgumentParser()
#
#     parser.add_argument(
#         '--dataset_name',
#         choices=['mit-bih', 'ptbxl', 'cinc'],
#         default='mit-bih',
#         type=str)
#
#     parser.add_argument(
#         '--beta_schedule',
#         choices=['cosine','linear', 'quadratic', 'sigmoid'],
#         default='cosine',
#         type=str)
#
#     parser.add_argument(
#         '--objective',
#         choices=['pred_x0','pred_v', 'pred_noise'],
#         default='pred_v',
#         type=str)
#
#     parser.add_argument(
#         '--seq_len',
#         help='sequence length',
#         default=100,
#         type=int)
#
#     parser.add_argument(
#         '--batch_size',
#         help='batch size for the network',
#         default=256,
#         type=int)
#
#     parser.add_argument(
#         '--n_head',
#         help='number of heads for the attention',
#         default=8,
#         type=int)
#
#     parser.add_argument(
#         '--hidden_dim',
#         help='number of hidden state',
#         default=256,
#         type=int)
#
#     parser.add_argument(
#         '--num_of_layers',
#         help='Number of Layers',
#         default=6,
#         type=int)
#
#     parser.add_argument(
#         '--training_epoch',
#         help='Diffusion Training Epoch',
#         default=5000,
#         type=int)
#
#     parser.add_argument(
#         '--timesteps',
#         help='Timesteps for Diffusion',
#         default=1000,
#         type=int)
#
#     args = parser.parse_args() 
#
#     return args
#


        

# def worker():    
#     # load config from root/configs/
#     cfg
#     segmenter = BaseSegmentation(cfg)
#
#     model_cfg =  load_args()
#
#      train_dt, test_dt, traces = load_data(cfg,)
#
#      real_data = next(iter(test_loader))  # kiem shape cua cac thanh phan dau
#
#      segment_method = cfgs.method 
#
     
# set up

#     device = 'cuda' if torch.cuda.is_available() else 'cpu'
#
#     mode = 'diffusion'

#     architecture = 'custom-transformers'

#     segment_method = cfgs.method

#     loss_mode = 'l1'
#
#     file_name = f'{architecture}-{dataset_name}-{loss_mode}-{beta_schedule}-{seq_len}-{objective}'
#
#     folder_name = f'saved_files/{time.time():.4f}-{file_name}'
#
#     pathlib.Path(folder_name).mkdir(parents=True, exist_ok=True) 
#
#     gan_fig_dir_path = f'{folder_name}/output/gan'
#
#     pathlib.Path(gan_fig_dir_path).mkdir(parents=True, exist_ok=True)
#
#     file_name_gan_fig = f'{file_name}-gan'
#
#     with open(f'{folder_name}/params.txt', 'w') as f:
#
#         json.dump(args.__dict__, f, indent=2)
#
#         f.close() 
#
#     writer = SummaryWriter(log_dir = folder_name, comment = f'{file_name}', flush_secs = 45) - cập nhật thêm thông tin về segment để biết được từ đâu

# optimizer

#     lr = 1e-4
#
#     betas = (0.9, 0.99)
#
#     optim = torch.optim.Adam(diffusion.parameters(), lr = lr, betas = betas)

    # model

#     model = TransEncoder(
#
#         features = features,
#         latent_dim = latent_dim,
#         num_heads = n_heads,
#         num_layers = num_layers
#
#     )
#
#     diffusion = GaussianDiffusion1D(
#         model,
#         seq_length = seq_len,
#         timesteps = timesteps,  
#         objective = objective, # pred_x0, pred_v
#         loss_type = 'l2',
#         beta_schedule = beta_schedule
#     )
#     diffusion = diffusion.to(device)



#  Loop
#     for running_epoch in tqdm(range(epochs)):
#
#                del tensor_name  #
#               torch.cuda.empty_cache()  # Giải phóng bộ nhớ đệm GPU ngay lập tức 
#               running_epoch += 1 
                # gc.collect()  # Gọi gc.collect() để giải phóng bộ nhớ đệm của Python ngay lập tức
# thiet lap de luu checkpoint khi ma het time VM 
# Điều chỉnh để OS thông báo nếu google colab ngắt giữa chừng
# import signal
#
# def handler(signum, frame):
#     print("Nhận SIGTERM, đang lưu checkpoint...")
#     save_checkpoint("ckpt/last.pt", model, optimizer, scheduler,
#                     scaler, epoch + 1, global_step, best_metric)
#     sys.exit(0)
#
# signal.signal(signal.SIGTERM, handler)
# signal.signal(signal.SIGUSR1, handler)  # SLURM hay dùng SIGUSR1 để báo sắp hết giờ


#SBATCH --signal=B:USR1@300   # báo trước 300s khi hết time
#SBATCH --time=24:00:00
# save checkpoint: best + last
#     torch.save({
# 
#         'epoch': running_epoch+1,
#         'diffusion_state_dict': diffusion.state_dict(),
#         'diffusion_optim_state_dict': optim.state_dict()
#
#         }, os.path.join(f'{folder_name}', f'{file_name}-final.pth')


def trainer():
    
    # if pathlib.Path('ckpt/last.pt').exists():
    #     checkpoint = torch.load('ckpt/last.pt')
    #     diffusion.load_state_dict(checkpoint['diffusion_state_dict'])
    #     optim.load_state_dict(checkpoint['diffusion_optim_state_dict'])
    #     start_epoch = checkpoint['epoch']
    # else:
    #     start_epoch = 0 
    
    

    # Optimizer

    # Model

    # Loop
    for running_epoch in tqdm(range(start_epoch, epochs)):
#         for i, data in enumerate(train_loader):
#
#             data = data.to(device)
#
#             batch_size = data.shape[0]
#
#             optim.zero_grad()
#
#             loss = diffusion(data)
#
#             loss.backward()
#
#             optim.step()
#              
#
#             if i%len(train_loader)==0:
#
#                 writer.add_scalar('Loss', loss.item(), running_epoch)
#
#             if i%len(train_loader)==0 and running_epoch%100==0:
#
#                 print(f'Epoch: {running_epoch+1}, Loss: {loss.item()}')
#
#             if i%len(train_loader)==0 and running_epoch%500==0:
#
#                 with torch.no_grad():
#
#                     samples = diffusion.sample(len(test_data))
#
#                     samples = samples.cpu().numpy()
#
#                     samples = samples.transpose(0, 2, 1)
#
#                     np.save(f'{folder_name}/synth-{dataset_name}-{seq_len}-{running_epoch}.npy', samples)
#

    # save checkpoint 

def trainer():

    return

def main():
    

if __name__ == main():
    main()
