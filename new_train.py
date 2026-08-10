"""Training 
Adjust dataset paths, source face path, batch size, watermark length, video shape,
and epoch count here when running a new experiment.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
from model import GIFGAN
from decoders import Decoder
from encoders import Encoder
from adv import Adv
from loader import DataLoader
import torchvision
from torchvision import transforms
import torch
import numpy as np
import random
from torch.utils.data import DataLoader as TorchDataLoader
from MobileFaceSwap.mfs_noise import MobileFaceSwapNoise
from SimSwap.simswap_swapper import SimSwapFaceSwapper
from ghost.ghost_swapper import GhostNoise


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def train():
    set_seed(42)
    # Dataset and source-face configuration for the current training run.
    train = DataLoader('/home/datasets/new_test', batch_size=8,shuffle=True, drop_last=True)
    validation = DataLoader('/home/datasets/new_test',batch_size=8,shuffle=True, drop_last=True)
    
    source_face_path = '/home/datasets/sourceface/Iron_man.jpg'
  
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   
    # External forgery models are loaded once and frozen, then used as noise layers.
    mfs_noise = MobileFaceSwapNoise(source_face_path=source_face_path, device=device)
    mfs_noise.eval() 
    for param in mfs_noise.parameters():
        param.requires_grad = False 
  
    ghost_noise = GhostNoise(source_face_path=source_face_path, device=device)
    ghost_noise.eval() 
    for param in ghost_noise.parameters():
        param.requires_grad = False 

    simswap_noise = SimSwapFaceSwapper(source_face_path=source_face_path, device=device)
    simswap_noise.eval() 
    for param in simswap_noise.parameters():
        param.requires_grad = False

    # Build GIFGuard with the encoder, decoder, discriminator, and selected attack layers.
    GIFMarking= GIFGAN(Encoder, Decoder, Adv,  msgbitnum=128, videoshape=(10, 256, 256) ,data_depth=10, hidden_size=64, cuda=True,
                     verbose=True, ghost_noise_layer=ghost_noise, simswap_noise_layer=simswap_noise, mfs_noise_layer=mfs_noise, log_dir='log_111_1')
    GIFMarking.fit(train, validation,  epochs=50, choose=None)

if __name__ == '__main__':
    train()
