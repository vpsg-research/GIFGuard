"""Spatiotemporal watermark decoder modules for GIFGuard."""
import torch
from torch import nn
import torch.nn.functional as F

class SEBlock3D(nn.Module):
    """Channel-attention block used to refine 3D features."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False), 
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, t, h, w = x.size()
        y = F.adaptive_avg_pool3d(x, 1).view(b, c)
        y = self.fc(y).view(b, c, 1, 1, 1)
        return x * y

class Decoder(nn.Module):
    """DIRD decoder that recovers watermark bits from attacked or distorted GIF frames."""

    def __init__(self, ecc_n, videoshape):
        super().__init__()
        # --- Encoder Blocks (Downsampling) with SE ---
        self.enc1 = nn.Sequential( nn.Conv3d(3, 64, 3, 1, 1), nn.BatchNorm3d(64), nn.LeakyReLU())
        self.se1 = SEBlock3D(64) 
        self.enc2 = nn.Sequential( nn.Conv3d(64, 128, 3, (1,2,2), 1), nn.BatchNorm3d(128), nn.LeakyReLU())
        self.se2 = SEBlock3D(128) 
        self.enc3 = nn.Sequential(nn.Conv3d(128, 256, 3, (2,2,2), 1), nn.BatchNorm3d(256), nn.LeakyReLU())
        self.se3 = SEBlock3D(256) 
        self.enc4 = nn.Sequential( nn.Conv3d(256, 256, 3, (2,2,2), 1), nn.BatchNorm3d(256), nn.LeakyReLU()) 
        self.se_bottleneck = SEBlock3D(channels=256) 
        # --- Decoder Blocks (Upsampling) with SE ---
        self.dec1 = nn.Sequential(nn.ConvTranspose3d(256, 128, 3, stride=(2,2,2), padding=1, output_padding=1),  nn.BatchNorm3d(128), nn.LeakyReLU())
        self.se_up1 = SEBlock3D(128) 
        self.dec2 = nn.Sequential( nn.ConvTranspose3d(128, 64, 3, stride=(2,2,2), padding=1, output_padding=1), nn.BatchNorm3d(64), nn.LeakyReLU())
        self.se_up2 = SEBlock3D(64) 
        self.dec_out = nn.Conv3d(64, 16, 1) 
        self.feat_norm = nn.BatchNorm3d(16, affine=True)
        
        # Infer the flattened feature size from the configured gif shape.
        dummy_input = torch.randn(1, 3, *videoshape)
        x = self.enc1(dummy_input)
        x = self.se1(x)
        x = self.enc2(x)
        x = self.se2(x)
        x = self.enc3(x)
        x = self.se3(x)
        x = self.enc4(x)
        x = self.se_bottleneck(x)
        x = self.dec1(x)
        x = self.se_up1(x)
        x = self.dec2(x)
        x = self.se_up2(x)
        dummy_output = self.dec_out(x)

        flattened_size = dummy_output.view(1, -1).size(1)

        self.fc = nn.Linear(flattened_size, ecc_n)
     

    def forward(self, video):
        # Use RGB channels for watermark recovery and ignore auxiliary channels.
        x = video[:, :3, :, :, :]
        x = self.enc1(x)
        x = self.se1(x)
        
        x = self.enc2(x)
        x = self.se2(x)
        
        x = self.enc3(x)
        x = self.se3(x)
        
        # Encode global spatiotemporal evidence, then upsample to a compact recovery feature map.
        x = self.enc4(x)
        x = self.se_bottleneck(x) # Bottleneck
        
        # --- Upsampling ---
        x = self.dec1(x)
        x = self.se_up1(x)
        
        x = self.dec2(x)
        x = self.se_up2(x)
        
        # --- Head ---
        x = self.dec_out(x)
        x = self.feat_norm(x) 
        x = torch.flatten(x, 1)
        return self.fc(x)
