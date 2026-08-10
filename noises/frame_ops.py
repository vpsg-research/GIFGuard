# -*- coding: utf-8 -*-
import random
import torch

def drop_frames(x: torch.Tensor):
    B, C, F, H, W = x.shape
    device = x.device
    if F < 4:
        return x
    zero_frame = torch.zeros((B, C, 1, H, W), device=device, dtype=x.dtype)
    frames = list(torch.chunk(x, F, dim=2)) 
    
    guaranteed_keep = {0, F - 1}
    middle_indices = list(range(1, F - 1))
    middle_keep = random.sample(middle_indices, 1)
    guaranteed_keep.update(middle_keep)
    
    all_indices = set(range(F))
    random_fill_indices = all_indices - guaranteed_keep
    out = []
    for i in range(F):
        if i in guaranteed_keep:
            out.append(frames[i])
        
        elif i in random_fill_indices:
            if random.random() < 0.3: 
                out.append(frames[i])  
            else:
                out.append(zero_frame) 
        
    return torch.cat(out, dim=2)


def shuffle_frames(x: torch.Tensor, shuffle_idx: list = None):
    """
    Randomly shuffles the frame order.

    Args:
        x: (B, C, F, H, W)
        shuffle_idx: Externally specified new order (optional).

    Returns:
        (B, C, F, H, W)
    """
    B, C, F, H, W = x.shape
    if shuffle_idx is None:
        idx = torch.randperm(F, device=x.device)
    else:
        assert len(shuffle_idx) == F
        idx = torch.tensor(shuffle_idx, device=x.device)

    return x[:, :, idx, :, :]