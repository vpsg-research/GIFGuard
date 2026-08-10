import torch
import torch.nn as nn
from typing import Tuple

class RandomCrop(nn.Module):
    
    def __init__(self, scale_range: Tuple[float, float] = (0.8, 1.0), fill_value: float = 0.0):
        super(RandomCrop, self).__init__()
        self.scale_range = scale_range
        self.fill_value = fill_value
        if not 0.0 <= self.scale_range[0] <= self.scale_range[1] <= 1.0:
            raise ValueError("scale_range[0, 1]")

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if not input.dim() == 5:
            raise ValueError(f"Expected 5D tensor (B,C,F,H,W), got {input.shape}")

        B, C, F, H, W = input.shape
        device = input.device

        # scale shape: (B,)
        scale = (torch.rand((B,), device=device) * (self.scale_range[1] - self.scale_range[0])) + self.scale_range[0]
        
        H_new = (H * scale).int()
        W_new = (W * scale).int()
        
        # (B,)
        top = torch.empty((B,), dtype=torch.int, device=device)
        left = torch.empty((B,), dtype=torch.int, device=device)
        
        for i in range(B):
            top[i] = torch.randint(0, H - H_new[i] + 1, (1,), device=device)
            left[i] = torch.randint(0, W - W_new[i] + 1, (1,), device=device)

        output = input.clone()
        mask_y = torch.arange(H, device=device).view(1, H, 1).expand(B, H, W)
        mask_x = torch.arange(W, device=device).view(1, 1, W).expand(B, H, W)


        top_b = top.view(-1, 1, 1)
        left_b = left.view(-1, 1, 1)
        h_new_b = H_new.view(-1, 1, 1)
        w_new_b = W_new.view(-1, 1, 1)

        # (B, H, W)
        inside_y = (mask_y >= top_b) & (mask_y < top_b + h_new_b)
        inside_x = (mask_x >= left_b) & (mask_x < left_b + w_new_b)
        
        # (B, H, W)
        inside_mask = inside_y & inside_x
    
        # (B, H, W) -> (B, 1, 1, H, W)
        mask_5d = inside_mask.view(B, 1, 1, H, W)
        output.masked_fill_(~mask_5d, self.fill_value)
        
        return output

    def __repr__(self):
        return f"{self.__class__.__name__}(scale_range={self.scale_range}, fill_value={self.fill_value})"