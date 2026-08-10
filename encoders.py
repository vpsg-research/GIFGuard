"""Spatiotemporal watermark encoder modules for GIFGuard."""
import torch
from torch import nn
import torch.nn.functional as F

class SEBlock3D(nn.Module):
    """Channel-attention block for emphasizing informative spatiotemporal features."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, t, h, w = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1, 1)
        return x * y.expand_as(x)


class Encoder(nn.Module):
    """STARE encoder that embeds message bits as a small residual over RGB GIF frames."""

    def __init__(self, ecc_n, videoshape):
        super().__init__()
        self.alpha = 0.2 
        self.videoshape = videoshape
       
        temporal_dim = videoshape[0] // 2 
        self.msg_channels = 32
        self.msg_reshape = nn.Sequential(nn.Linear(ecc_n, self.msg_channels * temporal_dim * (videoshape[1] // 8) * (videoshape[2] // 8)),nn.LeakyReLU(inplace=True))
        self.msg_norm = nn.BatchNorm3d(self.msg_channels, affine=True)
        self.msg_up = nn.Upsample(size=(videoshape[0] // 2, videoshape[1], videoshape[2]), mode='trilinear', align_corners=False)
        self.msg_se = SEBlock3D(self.msg_channels + 3)  

        self.conv1 = nn.Sequential(nn.Conv3d(self.msg_channels + 3, 16, 3, stride=1, padding=1),nn.BatchNorm3d(16), nn.LeakyReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv3d(16, 32, 3, stride=2, padding=1), nn.BatchNorm3d(32),  nn.LeakyReLU(inplace=True), nn.Conv3d(32, 32, 3, stride=1, padding=1), nn.BatchNorm3d(32), nn.LeakyReLU(inplace=True))
        self.conv3 = nn.Sequential(nn.Conv3d(32, 64, 3, stride=2, padding=1),  nn.BatchNorm3d(64), nn.LeakyReLU(inplace=True), nn.Conv3d(64, 64, 3, stride=1, padding=1),nn.BatchNorm3d(64),  nn.LeakyReLU(inplace=True))
        self.conv4 = nn.Sequential(nn.Conv3d(64, 128, 3, stride=2, padding=1),  nn.BatchNorm3d(128),nn.LeakyReLU(inplace=True), nn.Conv3d(128, 128, 3, stride=1, padding=1), nn.BatchNorm3d(128),  nn.LeakyReLU(inplace=True))
        self.conv5 = nn.Sequential(nn.Conv3d(128 + 64, 64, 3, padding=1),nn.BatchNorm3d(64), nn.LeakyReLU(inplace=True), nn.Conv3d(64, 64, 3, stride=1, padding=1),nn.BatchNorm3d(64), nn.LeakyReLU(inplace=True))
        self.conv6 = nn.Sequential(nn.Conv3d(64 + 32, 32, 3, padding=1),nn.BatchNorm3d(32), nn.LeakyReLU(inplace=True), nn.Conv3d(32, 32, 3, stride=1, padding=1), nn.BatchNorm3d(32),nn.LeakyReLU(inplace=True))
        self.conv7 = nn.Sequential(nn.Conv3d(32 + 16, 16, 3, padding=1),nn.BatchNorm3d(16), nn.LeakyReLU(inplace=True), nn.Conv3d(16, 16, 3, stride=1, padding=1),nn.BatchNorm3d(16), nn.LeakyReLU(inplace=True))
        
        self.conv8 = nn.Sequential(
            nn.Conv3d(16, 16, 3, padding=1), nn.BatchNorm3d(16), nn.LeakyReLU(inplace=True),nn.Conv3d(16, 3, 1), )

    def forward(self, video, encoded_msgbit):
        # Preserve non-RGB channels and only watermark the RGB content.
        video_rgb = video[:, :3, :, :, :]
        video_extra = video[:, 3:, :, :, :]  

       
        # Project the watermark bits into a spatiotemporal feature volume aligned with the input GIF.
        input_temporal_dim = video.size(2)
        temporal_dim_for_reshape = input_temporal_dim // 2
        msg = self.msg_reshape(encoded_msgbit - 0.5).reshape(-1, self.msg_channels, input_temporal_dim // 2,self.videoshape[1] // 8, self.videoshape[2] // 8)
        msg = self.msg_norm(msg)
        msg = self.msg_up(msg)
        msg = F.interpolate(msg, size=(input_temporal_dim, self.videoshape[1], self.videoshape[2]), mode='trilinear', align_corners=False)

       
        # Fuse message features with video features through a 3D U-Net-style residual path.
        x = torch.cat([video_rgb, msg], dim=1)
        x = self.msg_se(x)

        conv1 = self.conv1(x)
        conv2 = self.conv2(conv1)
        conv3 = self.conv3(conv2)
        conv4 = self.conv4(conv3)

        up_conv4 = F.interpolate(conv4, size=conv3.shape[2:], mode='trilinear', align_corners=False)
        conv5 = self.conv5(torch.cat([conv3, up_conv4], dim=1))
        up_conv5 = F.interpolate(conv5, size=conv2.shape[2:], mode='trilinear', align_corners=False)
        conv6 = self.conv6(torch.cat([conv2, up_conv5], dim=1))
        up_conv6 = F.interpolate(conv6, size=conv1.shape[2:], mode='trilinear', align_corners=False)
        conv7 = self.conv7(torch.cat([conv1, up_conv6], dim=1))

    
        # Add a scaled residual to keep the watermarked frames visually close to the cover GIF.
        residual = self.conv8(conv7)
        
        video_rgb_out = video_rgb + self.alpha * residual
        return torch.cat([video_rgb_out, video_extra], dim=1)
