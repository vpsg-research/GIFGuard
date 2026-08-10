import torch
import torch.nn.functional as F
import numpy as np

y_table =torch.tensor([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]
], dtype=torch.float32).unsqueeze(0).unsqueeze(0).unsqueeze(0)

c_table =torch.tensor([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99]
], dtype=torch.float32).unsqueeze(0).unsqueeze(0).unsqueeze(0)


def rgb_to_ycbcr_jpeg(image):
    """
    Converts a batch of RGB images to YCbCr JPEG format.
    Args:
        image (torch.Tensor): Batch of RGB images of shape [B, 3, H, W] or [B, 3, T, H, W].
    Returns:
        torch.Tensor: Batch of YCbCr images of the same shape.
    """
    original_dim = len(image.shape)
    if original_dim == 5:
        B, C, T, H, W = image.shape
        if C != 3:
             raise ValueError("Input image must be a batch of 3-channel RGB images")
        # Reshape to 4D: [B, 3, T, H, W] -> [B*T, 3, H, W]
        image = image.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
    elif original_dim == 4:
        
        B_orig, C_orig, H_orig, W_orig = image.shape
        B, C, H, W = image.shape
        if C != 3:
             raise ValueError("Input image must be a batch of 3-channel RGB images")
    else:
        raise ValueError("Input image must be 4D [B, 3, H, W] or 5D [B, 3, T, H, W]")

    matrix = torch.tensor(
        [[0.299, 0.587, 0.114],
         [-0.168736, -0.331264, 0.5],
         [0.5, -0.418688, -0.081312]],
        device=image.device, dtype=image.dtype)

    shift = torch.tensor([0., 128., 128.], device=image.device, dtype=image.dtype)
    image_permuted = image.permute(0, 2, 3, 1)
    b_4d, h_4d, w_4d, c_4d = image_permuted.shape # b_4d is B or B*T
    image_reshaped = image_permuted.reshape(b_4d, -1, 3)
    result = torch.matmul(image_reshaped, matrix.t())
    result = result.view(b_4d, h_4d, w_4d, 3)
    result += shift.view(1, 1, 1, 3)
    result = result.permute(0, 3, 1, 2) # Shape [B*T, 3, H, W] or [B, 3, H, W]
   

    if original_dim == 5:
        # Reshape back to 5D: [B*T, 3, H, W] -> [B, T, 3, H, W] -> [B, 3, T, H, W]
        result = result.view(B, T, C, H, W).permute(0, 2, 1, 3, 4)

    return result
def _get_dct_matrix(device):
    
    pi = torch.pi
    n = torch.arange(8, device=device, dtype=torch.float32)
    k = n.view(-1, 1) # k is rows [0..7], n is cols [0..7]
    
    # D[k, n] = C(k) * cos( (2n+1)k*pi / 16 )
    D = torch.cos((pi * (2 * n + 1) * k) / 16.0)

    scale = torch.full((8,), torch.sqrt(torch.tensor(2.0/8.0, device=device)), device=device)
    scale[0] = torch.sqrt(torch.tensor(1.0/8.0, device=device))
    
    D = D * scale.view(-1, 1)
    
    return D, D.t()

def dct_8x8(image):
    """
    Compute the DCT transform for each 8x8 block 
    Input:
        image: [B, C, T, H, W] or [B, C, H, W] tensor
    Output:
        [B, C, T, H, W] or [B, C, H, W] tensor 
    """
    
    original_dim = len(image.shape)
    
    if len(image.shape) == 4:
        image = image.unsqueeze(2)  
    
    B, C, T, H, W = image.shape
    

    if H % 8 != 0 or W % 8 != 0:
        raise ValueError("Image dimensions must be multiples of 8")
    
   
    D_dct, _ = _get_dct_matrix(image.device)

    # [B, C, T, H//8, 8, W//8, 8]
    image_blocks = image.view(B, C, T, H//8, 8, W//8, 8)
    # [B, C, T, H//8, W//8, 8, 8]
    image_blocks = image_blocks.permute(0, 1, 2, 3, 5, 4, 6).contiguous()
    
    
    dct_coeff = D_dct @ image_blocks @ D_dct.t()
    

    dct_coeff = dct_coeff.permute(0, 1, 2, 3, 5, 4, 6).contiguous()
    dct_coeff = dct_coeff.view(B, C, T, H, W)
    
   
    if original_dim == 4:
        dct_coeff = dct_coeff.squeeze(2)
    
    return dct_coeff

def idct_8x8(dct_coeff):
    """
    Compute inverse DCT transform for each 8x8 block 
    Input: [B, C, T, H, W] or [B, C, H, W] - batch, channels, time, height, width
    Output: [B, C, T, H, W] or [B, C, H, W] 
    """

    original_dim = len(dct_coeff.shape)
    
    if len(dct_coeff.shape) == 4:
        dct_coeff = dct_coeff.unsqueeze(2)  
    
    B, C, T, H, W = dct_coeff.shape

    if H % 8 != 0 or W % 8 != 0:
        raise ValueError("Image dimensions must be multiples of 8")

    D_dct, D_idct = _get_dct_matrix(dct_coeff.device)
    
    
    # [B, C, T, H//8, 8, W//8, 8]
    dct_blocks = dct_coeff.view(B, C, T, H//8, 8, W//8, 8)
    # [B, C, T, H//8, W//8, 8, 8]
    dct_blocks = dct_blocks.permute(0, 1, 2, 3, 5, 4, 6).contiguous()
    image_blocks = D_idct @ dct_blocks @ D_dct
    
    image_blocks = image_blocks.permute(0, 1, 2, 3, 5, 4, 6).contiguous()
    image_blocks = image_blocks.view(B, C, T, H, W)
    
   
    if original_dim == 4:
        image_blocks = image_blocks.squeeze(2)
    
    return image_blocks

def y_quantize(y, factor=1):
    """
    Quantize Y component DCT coefficients.
    Input: [B, C, T, H, W] or [B, C, H, W] - batch, channels, time, height, width
    Output: [B, C, T, H, W] or [B, C, H, W] 
    """
    
    original_dim = len(y.shape)
    
    if len(y.shape) == 5:
        B, C, T, H, W = y.shape
    elif len(y.shape) == 4:
        B, C, H, W = y.shape
        T = 1
        y = y.unsqueeze(2)  
    else:
        raise ValueError(f"no: {y.shape}")
    
    table = y_table.to(y.device)
    table = table * factor 
    table = table.repeat(1, 1, 1, H//8, W//8)  # [1, 1, 1, H//8, W//8, 8, 8]
    table = table.reshape(1, 1, 1, H, W)  # [1, 1, 1, H, W]
    result = torch.round(y / table)
    
    if original_dim == 4:
        result = result.squeeze(2)
    
    return result

def c_quantize(c,  factor=1):
    """
    Quantize CbCr component DCT coefficients.
    Input: [B, C, T, H, W] or [B, C, H, W] - batch, channels, time, height, width
    Output: [B, C, T, H, W] or [B, C, H, W] 
    """

    original_dim = len(c.shape)
    
    if len(c.shape) == 5:
        B, C, T, H, W = c.shape
    elif len(c.shape) == 4:
        B, C, H, W = c.shape
        T = 1
        c = c.unsqueeze(2)  
    else:
        raise ValueError(f"no: {c.shape}")
    
    table = c_table.to(c.device)
    table = table * factor
    table = table.repeat(1, 1, 1, H//8, W//8)  # [1, 1, 1, H//8, W//8, 8, 8]
    table = table.reshape(1, 1, 1, H, W)  # [1, 1, 1, H, W]
    result = torch.round(c / table)
    
    if original_dim == 4:
        result = result.squeeze(2)
    
    return result

def y_dequantize(y, factor=1):
    """
    Dequantize Y component DCT coefficients.
    Input: [B, C, T, H, W] or [B, C, H, W] - batch, channels, time, height, width
    Output: [B, C, T, H, W] or [B, C, H, W] 
    """
    
    original_dim = len(y.shape)
    
    if len(y.shape) == 5:
        B, C, T, H, W = y.shape
    elif len(y.shape) == 4:
        B, C, H, W = y.shape
        T = 1
        y = y.unsqueeze(2) 
    else:
        raise ValueError(f"no: {y.shape}")
    
    table = y_table.to(y.device)
    table = table * factor
    table = table.repeat(1, 1, 1, H//8, W//8)  # [1, 1, 1, H//8, W//8, 8, 8]
    table = table.reshape(1, 1, 1, H, W)  # [1, 1, 1, H, W]
    result = y * table
    
    if original_dim == 4:
        result = result.squeeze(2)
    
    return result

def c_dequantize(c, factor=1):
    """
    Dequantize CbCr component DCT coefficients.
    Input: [B, C, T, H, W] or [B, C, H, W] - batch, channels, time, height, width
    Output: [B, C, T, H, W] or [B, C, H, W] 
    """
   
    original_dim = len(c.shape)
    
    if len(c.shape) == 5:
        B, C, T, H, W = c.shape
    elif len(c.shape) == 4:
        B, C, H, W = c.shape
        T = 1
        c = c.unsqueeze(2) 
    else:
        raise ValueError(f"no: {c.shape}")
   
    table = c_table.to(c.device)
    table = table * factor
    table = table.repeat(1, 1, 1, H//8, W//8)  # [1, 1, 1, H//8, W//8, 8, 8]
    table = table.reshape(1, 1, 1, H, W)  # [1, 1, 1, H, W]
    result = c * table
    
    if original_dim == 4:
        result = result.squeeze(2)
    
    return result

def ycbcr_to_rgb_jpeg(image):
    """
    Convert YCbCr to RGB color space.
    Input: [B, C, T, H, W] or [B, C, H, W] - batch, channels, time, height, width
    Output: [B, C, T, H, W] or [B, C, H, W] 
    """
  
    original_dim = len(image.shape)
    
    # Get dimensions
    if len(image.shape) == 5:
        B, C, T, H, W = image.shape
    elif len(image.shape) == 4:
        B, C, H, W = image.shape
        T = 1
        image = image.unsqueeze(2)  
    else:
        raise ValueError(f"no: {image.shape}")
    
    # Reshape to 4D for processing
    image = image.permute(0, 2, 3, 4, 1).reshape(-1, H, W, 3)
    
    # Define transformation matrix
    matrix = torch.tensor([
        [1.0, 0.0, 1.402],
        [1.0, -0.344136, -0.714136],
        [1.0, 1.772, 0.0]
    ], device=image.device)
    
    # Subtract shift
    shift = torch.tensor([0., 128., 128.], device=image.device)
    image = image - shift.view(1, 1, 1, 3)
    
    # Apply transformation
    result = torch.matmul(image, matrix.t())
    
    # Reshape back
    result = result.reshape(-1, H, W, 3).permute(0, 3, 1, 2)
    
    # Reshape back to 5D
    result = result.reshape(B, T, 3, H, W).permute(0, 2, 1, 3, 4)
    
    if original_dim == 4:
        result = result.squeeze(2)

    
    return result

def jpeg_compress_decompress(image, factor=1.0):
    """
    Perform JPEG compression and decompression.
    Input: [B, C, T, H, W] - batch, channels, time, height, width (range [0, 255])
    Output: [B, C, T, H, W] (range [0, 255])
    """

    image_ycbcr = rgb_to_ycbcr_jpeg(image) 
    
    image_ycbcr_centered = image_ycbcr - 128.0
    
    dct_coeff = dct_8x8(image_ycbcr_centered) 
    y_comp = y_quantize(dct_coeff[:, 0:1], factor) 
    cbcr_comp = c_quantize(dct_coeff[:, 1:], factor) 
    y_comp = y_dequantize(y_comp, factor) 
    cbcr_comp = c_dequantize(cbcr_comp, factor) 
    dct_coeff = torch.cat([y_comp, cbcr_comp], dim=1) 
    image_ycbcr_centered_reconstructed = idct_8x8(dct_coeff) 
    image_ycbcr_reconstructed = image_ycbcr_centered_reconstructed + 128.0
    image_rgb = ycbcr_to_rgb_jpeg(image_ycbcr_reconstructed) 

    return image_rgb

def quality_to_factor(quality):
    """Convert quality value to scaling factor.
    Args:
        quality: Quality value between 0 and 100
    Returns:
        Scaling factor for quantization tables
    """
    if quality < 50:
        quality = 5000. / quality
    else:
        quality = 200. - quality*2
    return quality / 100.

def  jpeg_compress_decompress_gif(gif: torch.Tensor, quality: float = 75):
    
    assert gif.dim() == 5, "Input must be 5-D [B, C, F, H, W]"
    B, C, F, H, W = gif.shape
    
   
    factor = quality_to_factor(quality) #

   
    if C == 4:
        alpha_channel = gif[:, 3:, ...]  # [B, 1, F, H, W]
        rgb = gif[:, :3, ...]            # [B, 3, F, H, W]
    elif C == 3:
        alpha_channel = None
        rgb = gif
    else:
        raise ValueError(f"Input channels C must be 3 or 4, got {C}")

    rgb_255 = (rgb + 1.0) * 127.5
  
    compressed_rgb_255 = jpeg_compress_decompress(rgb_255, factor)
    compressed_rgb_norm = (compressed_rgb_255 / 127.5) - 1.0
    compressed_rgb_norm = torch.clamp(compressed_rgb_norm, -1.0, 1.0)

    if alpha_channel is not None:
        return torch.cat([compressed_rgb_norm, alpha_channel], dim=1)
    else:
        return compressed_rgb_norm