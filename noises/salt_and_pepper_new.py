import torch
import torch.nn as nn

def noise_saltand_pepper_3d(img_tensor: torch.Tensor) -> torch.Tensor:
    
    device = img_tensor.device 
    dtype = img_tensor.dtype
    shape = img_tensor.shape

    keep_mask = torch.bernoulli(torch.full(shape, 0.995, device=device, dtype=dtype))
    
    noise_mask = 1.0 - keep_mask

    salt_pepper_values = torch.where(
        torch.rand(shape, device=device) < 0.5,
        torch.full(shape, -1.0, device=device, dtype=dtype),
        torch.full(shape, 1.0, device=device, dtype=dtype)
    ).to(dtype)

    output = (img_tensor * keep_mask) + (salt_pepper_values * noise_mask)
    
    return output
