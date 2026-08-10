# -*- coding: utf-8 -*-
import imageio
import random
import os
import numpy as np
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import Dataset
_DEFAULT_MU = [ .5, .5, .5]
_DEFAULT_SIGMA = [ .5, .5, .5]

DEFAULT_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    
    transforms.ToTensor(),
    transforms.Normalize(_DEFAULT_MU, _DEFAULT_SIGMA),
])


class DataLoader(torch.utils.data.DataLoader):

    def __init__(self, path, transform=None, limit=np.inf, shuffle=True,
                 num_workers=8, batch_size=4, *args, **kwargs):


        super().__init__(
            customData(path, transform, limit),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            *args,
            **kwargs
        )
def default_loader(path):
    try:
        img_list = imageio.mimread(path)
        return img_list
    except Exception as e: 
        print(f"Cannot read image: {path}. Error: {e}")
        return [] 

class customData(Dataset):
    def __init__(self,  path, transform, limit=np.inf, loader=default_loader, num_frames=10):
        self.img_name = [os.path.join(path,i) for i in os.listdir(path)]
        self.limit = limit
        self.loader = loader
        self.num_frames = num_frames

    def __len__(self):
        return min(len(self.img_name),self.limit)

    def __getitem__(self, item):
        img_name = self.img_name[item]
       
        img_list = self.loader(img_name) 
        
       
        if not img_list:
            print(f"Warning: Skipping corrupted or unreadable file: {img_name}")
            
            return self.__getitem__((item + 1) % len(self.img_name))

        total_frames = len(img_list)
        if total_frames < self.num_frames:
            while len(img_list) < self.num_frames:
                img_list.extend(img_list)
            img_list = img_list[:self.num_frames]
        elif total_frames > self.num_frames:
            indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
            img_list = [img_list[i] for i in indices]

    
        img = np.stack(img_list, axis=0)
        img = torch.from_numpy(img).float()
        
        img = img.div_(127.5).sub_(1)
        img = img.permute([3, 0, 1, 2]) 
        
        
        if img.shape[0] == 3:
            alpha = torch.ones(1, self.num_frames, img.shape[2], img.shape[3])
            img = torch.cat([img, alpha], dim=0)

        return img


    

