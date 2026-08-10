# -*- coding: utf-8 -*-
"""Core GIFGuard training wrapper.

This file connects the encoder, decoder, discriminator, robustness noise layers,
metric computation, checkpointing, and sample visualization used during training.
"""
import gc
import inspect
import json
import csv
import os
from collections import Counter
import numpy as np
import torch.nn as nn
import random
import lpips
import cv2
import itertools
import sys
from adv import Adv
import imageio
from imageio import imread, imwrite
from torch.nn.functional import binary_cross_entropy_with_logits, mse_loss
from torch.optim import Adam
from torch.amp import GradScaler
from torch.amp import autocast
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from noises.jpeg_utils import jpeg_compress_decompress_gif
from noises.media_filter_3d import *
from noises.salt_and_pepper_new import *
from noises.gaussian import GaussianSmoothing,GaussianNoise
from noises.frame_ops import drop_frames, shuffle_frames
from noises.random_crop import RandomCrop
from utils.ber_metrics import calculate_ber
import kornia.metrics 
import kornia.losses 

# Metrics collected for train/validation logging after each epoch.
RES_LIST = [

   
    'val.encoder_mse',     
    'val.decoder_loss',    
    'val.psnr',            
    'val.ssim',            
    'val.lpips',
    'val.decoder_ber',     

   
    'train.encoder_mse',
    'train.decoder_loss',
    'train.psnr',
    'train.ssim',
    'train.lpips',
    'train.decoder_ber'
]

class GIFGAN(object):
    """High-level controller for watermark embedding, attack simulation, recovery, and logging."""

    def set_device(self, cuda=True):
        if cuda and torch.cuda.is_available():
            self.cuda = True
            self.device = torch.device('cuda')
        else:
            self.cuda = False
            self.device = torch.device('cpu')
    def __init__(self, encoder, decoder, adv, msgbitnum, videoshape, log_dir=None, **kwargs):
        self.msgbitnum = msgbitnum
        self.videoshape = videoshape
        kwargs['ecc_n'] = self.msgbitnum
        kwargs['videoshape'] = self.videoshape
        
        self.encoder = self._get_instance(encoder, kwargs)
        self.decoder = self._get_instance(decoder, kwargs)
        self.adv =  self._get_instance(adv, kwargs)
        self.set_device(kwargs.get('cuda', True))
        
        self.encoder.to(self.device)
        self.decoder.to(self.device)
        self.adv.to(self.device)
        self.cover_label = 1
        self.encoded_label = 0
        self.bce_with_logits_loss = nn.BCEWithLogitsLoss()
        self.loss_fn_alex = lpips.LPIPS(net='alex').to(self.device) 
        layers = {"0": 1.0, "12": 1.0}
        self.pre_optimizer = None
        self.decoder_optimizer = None
        self.adv_optimizer = None
        self.fit_metrics = None
        self.history = list()
        self.epochs = 0
        self.verbose = kwargs.get('verbose', True)
        self.ghost_noise_layer = kwargs.get('ghost_noise_layer', None)
        self.simswap_noise_layer = kwargs.get('simswap_noise_layer', None)
        self.mfs_noise_layer = kwargs.get('mfs_noise_layer', None)
        self.scaler = GradScaler()
        self.log_dir = log_dir
        if log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            self.train_samples_path = os.path.join(self.log_dir, 'train_samples')
            self.val_samples_path = os.path.join(self.log_dir, 'val_samples')
            os.makedirs(self.train_samples_path, exist_ok=True)
            os.makedirs(self.val_samples_path, exist_ok=True)
        self.kwargs = kwargs

    def _get_instance(self, class_or_instance, kwargs):
        if not inspect.isclass(class_or_instance):
            return class_or_instance
        argspec = inspect.getfullargspec(class_or_instance.__init__).args
        argspec.remove('self')
        init_args = {arg: kwargs[arg] for arg in argspec}
        return class_or_instance(**init_args)

    def set_device(self, cuda=True):
        if cuda and torch.cuda.is_available():
            self.cuda = True
            self.device = torch.device('cuda')
        else:
            self.cuda = False
            self.device = torch.device('cpu')
            
    def _get_optimizers(self):
        # Encoder and decoder are optimized jointly; the discriminator has a separate optimizer.
        _dec_list = list(self.encoder.parameters()) + list(self.decoder.parameters())
        decoder_optimizer = Adam(_dec_list, lr=1e-4)
        _adv_list = list(self.adv.parameters())
        adv_optimizer = Adam(_adv_list, lr=1e-4)
        return decoder_optimizer, adv_optimizer
    
    def _encode_core(self, cover, secret_bits, *, training: bool, quantize: bool = False, choose: int = None, epoch: int = 1, total_epochs: int = 50):
        # Shared pipeline for training, validation, and sampling: embed bits, apply one attack, then decode.
        generated = self.encoder(cover, secret_bits)       
        if choose is None:
            # Curriculum: start with identity/simple distortions, then gradually include forgery models.
            simple_noise_pool = list(range(8)) 
            complex_noise_pool = list(range(8, 12)) 

            if epoch <= 3:
                rand_num = 0 
            elif epoch <= 10:
                rand_num = random.choice(simple_noise_pool) 
            elif epoch <= 20:
                if random.random() < 0.7: 
                    rand_num = random.choice(simple_noise_pool)
                else: 
                    rand_num = random.choice(complex_noise_pool)
            elif epoch <= 35:
                if random.random() < 0.5: 
                    rand_num = random.choice(simple_noise_pool)
                else: 
                    rand_num = random.choice(complex_noise_pool)
            else:
                if random.random() < 0.4: 
                    rand_num = random.choice(simple_noise_pool)
                else:
                    rand_num = random.choice(complex_noise_pool)
            
        else:
            if isinstance(choose, (list, tuple)):
                rand_num = random.choice(choose)
            else:
                rand_num = choose
                
        noised = self._apply_noise(generated, rand_num)
        if quantize and not training:       
            noised = (255.0 * (noised + 1.0) / 2.0).long()
            noised = 2.0 * noised.float() / 255.0 - 1.0
        decoded_bits = self.decoder(noised)
        return generated, noised, decoded_bits

    def _apply_noise(self, generated, rand_num: int):
        # Noise IDs: 0 identity, 1-8 built-in distortions, 9-11 external forgery models.
        if rand_num == 0:         
            return generated
        if rand_num == 1:         
            return drop_frames(generated)
        if rand_num == 2:          
            return shuffle_frames(generated)
        if rand_num == 3:         
            return median_blur3d(generated)
        if rand_num == 4:         
            return noise_saltand_pepper_3d(generated)
        if rand_num == 5:         
            return jpeg_compress_decompress_gif(generated)
        if rand_num == 6:         
            smoothing = GaussianSmoothing(channels=4, kernel_size=5, sigma=1).to(generated.device)
            generated = F.pad(generated, (2, 2, 2, 2, 2, 2), mode='replicate')
            return smoothing(generated)
        if rand_num == 7:         
            noise_layer = GaussianNoise(std=0.05, clamp_min=-1.0, clamp_max=1.0).to(generated.device) 
            return noise_layer(generated)
        if rand_num == 8:         
            cropper = RandomCrop(scale_range=(0.8, 1.0)).to(generated.device)
            return cropper(generated)
        if rand_num == 9:          
            return self.ghost_noise_layer(generated)
        if rand_num == 10:         
            return self.simswap_noise_layer(generated)
        if rand_num == 11:          
            return self.mfs_noise_layer(generated)
        return generated           

    
    def _encode_decode(self, cover, secret, choose=None):
       
        return self._encode_core(cover, secret, training=True, quantize=False, choose=choose)

    def _encode_val(self, cover, secret, choose=None, quantize=False):
    
        return self._encode_core(cover, secret, training=False, quantize=quantize, choose=choose)
    
    def compute_losses(self, cover, generated, secret_bits, decoded_logits):
        # Balance visual fidelity of watermarked GIFs with bit recovery accuracy.
        encoder_mse = F.mse_loss(generated[:, :3, :, :, :], cover[:, :3, :, :, :])
        decoder_loss_bce = F.binary_cross_entropy_with_logits(decoded_logits, secret_bits)
        return encoder_mse, decoder_loss_bce
    
    def train(self, train_loader, metrics, epoch, total_epochs,choose=None):
        # One training epoch alternates discriminator updates and encoder/decoder updates.
        self.encoder.train()
        self.decoder.train()
        self.adv.train()
        
        progress_bar = tqdm(train_loader, total=len(train_loader), desc="Train",disable=not self.verbose)
        
        for cover in progress_bar:
            cover= cover.to(self.device)
            secret_bits = torch.randint(0, 2, (cover.size(0), self.msgbitnum), dtype=torch.float32).to(self.device)
            self.adv_optimizer.zero_grad()
            with autocast(device_type='cuda', dtype=torch.float16):
                with torch.no_grad():
                    if cover.size(1) == 3:
                        alpha = torch.ones(cover.size(0), 1, *cover.shape[2:], device=self.device)
                        cover_4ch = torch.cat([cover, alpha], dim=1)
                    else:
                        cover_4ch = cover
                    generated_for_adv, _, _ = self._encode_core(cover, secret_bits, training=True, choose=choose, epoch=epoch, total_epochs=total_epochs)
                
                cover_score = self.adv(cover_4ch)
                generated_score = self.adv(generated_for_adv.detach())
                adv_loss = self.bce_with_logits_loss(cover_score, torch.ones_like(cover_score)) + self.bce_with_logits_loss(generated_score, torch.zeros_like(generated_score))

            self.scaler.scale(adv_loss).backward()
            self.scaler.unscale_(self.adv_optimizer) 
            torch.nn.utils.clip_grad_norm_(self.adv.parameters(), max_norm=1.0)
            self.scaler.step(self.adv_optimizer)
            self.scaler.update()

            self.decoder_optimizer.zero_grad()
            with autocast(device_type='cuda', dtype=torch.float16):
                generated, noised, decoded_logits = self._encode_core(cover, secret_bits, training=True, choose=choose, epoch=epoch, total_epochs=total_epochs)
                encoder_mse, decoder_loss_bce = self.compute_losses(cover, generated, secret_bits, decoded_logits)
                d_on_encoded = self.adv(generated)
                d_loss_on_encoded = self.bce_with_logits_loss(d_on_encoded, torch.ones_like(d_on_encoded))
            
                B, C_total, T, H, W = generated.shape 
                generated_rgb = generated[:, :3, ...] 
                cover_rgb = cover[:, :3, ...]   
                C_rgb = 3 

                generated_flat = generated_rgb.permute(0, 2, 1, 3, 4)
                generated_flat = generated_flat.reshape(B * T, C_rgb, H, W) 
                cover_flat = cover_rgb.permute(0, 2, 1, 3, 4).reshape(B * T, C_rgb, H, W)
                loss_lpips_all_frames = self.loss_fn_alex(generated_flat, cover_flat)
                loss_lpips = loss_lpips_all_frames.mean() 
                
                weight_mse = 1.0
                weight_lips = 5.0
                weight_decoder = 80.0 + 200.0 * (epoch / total_epochs)
                weight_adv = 0.01
                total_gen_loss = (weight_mse * encoder_mse + 
                                  weight_lips * loss_lpips + 
                                  weight_decoder * decoder_loss_bce +  
                                  weight_adv * d_loss_on_encoded 
                                  )

            self.scaler.scale(total_gen_loss).backward()
            _dec_list = list(self.encoder.parameters()) + list(self.decoder.parameters())
            self.scaler.unscale_(self.decoder_optimizer) 
            torch.nn.utils.clip_grad_norm_(_dec_list, max_norm=1.0)
            self.scaler.step(self.decoder_optimizer)
            self.scaler.update()

            with torch.no_grad():
                B, C_total, T, H, W = cover.shape
                C_rgb = 3 
                cover_flat = cover[:, :C_rgb, ...].permute(0, 2, 1, 3, 4).reshape(B * T, C_rgb, H, W)
                gen_flat = generated[:, :C_rgb, ...].permute(0, 2, 1, 3, 4).reshape(B * T, C_rgb, H, W)
                train_psnr = (-kornia.losses.psnr_loss(gen_flat, cover_flat, max_val=2.0)).item()
                train_ssim = (1 - 2 * kornia.losses.ssim_loss(gen_flat, cover_flat, window_size=11, max_val=2.0, reduction='mean')).item()
                train_lpips = loss_lpips.item()
                decoded_bits = (torch.sigmoid(decoded_logits) > 0.5).byte()
                train_ber = calculate_ber(decoded_bits.float(), secret_bits)
                
                metrics['train.encoder_mse'].append(encoder_mse.item())
                metrics['train.decoder_loss'].append(decoder_loss_bce.item())
                metrics['train.psnr'].append(train_psnr)
                metrics['train.ssim'].append(train_ssim)
                metrics['train.lpips'].append(train_lpips)
                metrics['train.decoder_ber'].append(train_ber)
    
    def _validate(self, val_loader, metrics, choose=None, epoch=1, total_epochs=1):
        # Evaluation keeps the model frozen and measures recovery quality under the selected noise.

        self.encoder.eval()
        self.decoder.eval()
        self.adv.eval()
        
        with torch.no_grad():
            progress_bar = tqdm(val_loader, total=len(val_loader), desc="Validation", disable=not self.verbose)
            for cover in progress_bar:
                if cover.dim() == 4:
                    cover = cover.unsqueeze(1)
                    cover = cover.repeat(1, 4, 1, 1, 1)
                cover = cover.to(self.device)
    
                secret_bits = torch.randint(0, 2, (cover.size(0), self.msgbitnum), dtype=torch.float32, device=self.device)
                
                generated, noised, decoded_logits = self._encode_core( cover, secret_bits, training=False, quantize=True, choose=choose)
                encoder_mse, decoder_loss = self.compute_losses(cover, generated, secret_bits, decoded_logits)
                B, C_total, T, H, W = cover.shape
                C_rgb = 3
                cover_flat = cover[:, :C_rgb, ...].permute(0, 2, 1, 3, 4).reshape(B * T, C_rgb, H, W)
                gen_flat = generated[:, :C_rgb, ...].permute(0, 2, 1, 3, 4).reshape(B * T, C_rgb, H, W)

                val_psnr = (-kornia.losses.psnr_loss(gen_flat, cover_flat, max_val=2.0)).item()
               
                val_ssim = (1 - 2 * kornia.losses.ssim_loss(gen_flat, cover_flat, window_size=11, max_val=2.0, reduction='mean')).item()
          
                val_lpips = self.loss_fn_alex(gen_flat, cover_flat).mean().item()
                
              
                decoded_bits = (torch.sigmoid(decoded_logits) > 0.5).byte()
                val_ber = calculate_ber(decoded_bits.float(), secret_bits)
                
                metrics['val.encoder_mse'].append(encoder_mse.item())
                metrics['val.decoder_loss'].append(decoder_loss.item())
                metrics['val.psnr'].append(val_psnr)
                metrics['val.ssim'].append(val_ssim)
                metrics['val.lpips'].append(val_lpips)
                metrics['val.decoder_ber'].append(val_ber)


    def fit(self, train_loader, val_loader,  epochs=1, **kwargs):
        # Full training loop: run epochs, validate, log metrics/samples, and save checkpoints.
        
        if self.decoder_optimizer is None:
            self.decoder_optimizer, self.adv_optimizer = self._get_optimizers()

        sample_data = None
        if self.log_dir:
            cover_val = next(iter(val_loader))
            cover_train= next(iter(train_loader))
            sample_data = {'cover_val': cover_val,'cover_train': cover_train,}

        total = self.epochs + epochs
        for epoch in range(1, epochs + 1):
            self.epochs += 1
            if self.verbose:
                print(f'Epoch {self.epochs}/{total}')
            
            metrics = {field: list() for field in RES_LIST}
            

            choose = kwargs.get('choose', None) 
            self.train(train_loader,  metrics, self.epochs, total, choose=choose)

            choose = kwargs.get('choose', None) 
            self._validate(val_loader,  metrics, choose=choose, epoch=self.epochs, total_epochs=total)

            if self.log_dir:
                self._log_epoch(metrics, sample_data, self.epochs, choose, total_epochs=total)

            if self.cuda:
                torch.cuda.empty_cache()
            gc.collect()


    def sample_image(self, samples_path, cover, epoch, sample_type, choose, total_epochs=1):
        # Save cover, watermarked, and attacked GIF samples for qualitative inspection.

        with torch.no_grad():
            cover = cover.to(self.device)

            secret_bits = torch.randint(0, 2, (cover.size(0), self.msgbitnum), dtype=torch.float32, device=self.device)
           
            generated, noised, _ = self._encode_core(cover, secret_bits,  training=False, quantize=True, choose=choose)
            samples = generated.size(0)
            
            for sample in range(samples):
   
                cover_path = os.path.join(samples_path, f'{sample}.{sample_type}_cover.gif')
                generated_name = f'{sample}.{sample_type}_generated-{epoch:02d}.gif'
                generated_path = os.path.join(samples_path, generated_name)
                noise_name = f'{sample}.{sample_type}_noise-{epoch:02d}.gif'
                noise_path = os.path.join(samples_path, noise_name)
                
                image = (cover[sample].permute(1, 2, 3, 0).detach().cpu().numpy() + 1.0) / 2.0
                imageio.mimwrite(cover_path, (255.0 * image).astype('uint8'))

                sampled = generated[sample].clamp(-1.0, 1.0).permute(1, 2, 3, 0)
                sampled = (sampled.detach().cpu().numpy() + 1.0) / 2.0
                imageio.mimwrite(generated_path, (255.0 * sampled).astype('uint8'))

                noised_to_save = noised[sample].clamp(-1.0, 1.0).permute(1, 2, 3, 0)
                noised_to_save = (noised_to_save.detach().cpu().numpy() + 1.0) / 2.0
                imageio.mimwrite(noise_path, (255.0 * noised_to_save).astype('uint8'))
                


    def _log_epoch(self, metrics, sample_data, epoch, choose, total_epochs=1):
        # Persist epoch metrics, visual samples, and model weights under the experiment log folder.


        self.sample_image(self.val_samples_path, sample_data['cover_val'], epoch, 'val', choose)
        self.sample_image(self.train_samples_path, sample_data['cover_train'], epoch, 'train', choose)

        fit_metrics = {k: np.mean(v) for k, v in metrics.items() if v}
        fit_metrics['epoch'] = epoch
        self.history.append(fit_metrics)

        metrics_path = os.path.join(self.log_dir, 'metrics.log')
        with open(metrics_path, 'w') as f:
            json.dump(self.history, f, indent=4)

        save_path = os.path.join(self.log_dir, f'epoch_{epoch}.pth')
        self.save(save_path)


    def save(self, path):
        # Only network weights are stored; epoch counters and metric history are reset on load.
        torch.save({
        'encoder': self.encoder.state_dict(),
        'decoder': self.decoder.state_dict(),
        'adv': self.adv.state_dict(),

    }, path)

    @classmethod
    def load(cls, path=None, cuda=True, **kwargs):

        checkpoint = torch.load(path, map_location='cpu')
        
        try:
            model = cls(**kwargs)
        except TypeError as e:
            print(f"Error: Missing required model initialization arguments. {e}")
            print("Please ensure all required parameters (e.g., 'encoder', 'decoder', 'adv', 'msgbitnum', 'videoshape') are provided when calling .load().")
            raise

        model.encoder.load_state_dict(checkpoint['encoder'])
        model.decoder.load_state_dict(checkpoint['decoder'])
        model.adv.load_state_dict(checkpoint['adv'])
        
        model.epochs = 0
        model.history = []

        model.set_device(cuda)
        print("Model weights loaded successfully (epochs and history were not restored).")
        return model
