"""Evaluation entry point for GIFGuard.

Configure the checkpoint path, validation data, source face, and noise IDs here
to evaluate watermark recovery under each attack setting.
"""
import torch
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import csv
import numpy as np
import random
import sys 
from tqdm import tqdm
from collections import defaultdict

try:
    from model import GIFGAN
    from decoders import Decoder
    from encoders import Encoder
    from adv import Adv
    from loader import DataLoader as CustomDataLoader
    from MobileFaceSwap.mfs_noise import MobileFaceSwapNoise
    from SimSwap.simswap_swapper import SimSwapFaceSwapper
    from ghost.ghost_swapper import GhostNoise
except ImportError as e:
    print(f"--- Import Error ---")
    print(f"Error: {e}")
    print("Please make sure this test.py script is in the same directory as the other .py files")
    print("(model.py, loader.py, encoders.py, etc.), or make sure the project package is installed correctly.")
    print("------------------")
    exit()

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def run_test(args):
   
    set_seed(42)

    # Noise IDs must stay aligned with GIFGAN._apply_noise in model.py.
    noise_map = {
        "00_Identity": 0,
        "01_DropFrames": 1,
        "02_ShuffleFrames": 2,
        "03_Median": 3,
        "04_SaltPepper": 4,
        "05_JPEG": 5,
        "06_GaussianBlur": 6,
        "07_GaussianNoise": 7,
        "08_RandomCrop": 8,
        "09_Ghost": 9,
        "10_SimSwap": 10,
        "11_MobileFaceSwap": 11,
    }

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cuda_available = torch.cuda.is_available()
    print(f"Using device: {device}")

    
    print("Initializing deepfake noise layers...")
    # Initialize external forgery models once and freeze them for deterministic evaluation.
    try:
        mfs_layer = MobileFaceSwapNoise(source_face_path=args.source_face, device=device)
        ghost_layer = GhostNoise(source_face_path=args.source_face, device=device)

        print("Initializing SimSwap models (applying arg-parser fix)...")
        original_argv = sys.argv
        sys.argv = [original_argv[0]] 
        
        simswap_layer = SimSwapFaceSwapper(source_face_path=args.source_face, device=device)
        
        sys.argv = original_argv  
        print("SimSwap fix applied successfully.")
        
       
        mfs_layer.eval(); [p.requires_grad_(False) for p in mfs_layer.parameters()]
        ghost_layer.eval(); [p.requires_grad_(False) for p in ghost_layer.parameters()]
        simswap_layer.eval(); [p.requires_grad_(False) for p in simswap_layer.parameters()]
    except Exception as e:
        print(f"Error while loading deepfake noise layers: {e}")
        print(f"Please make sure the --source_face path '{args.source_face}' is correct.")
        return


    try:
        videoshape = tuple(map(int, args.videoshape.split(',')))
        if len(videoshape) != 3: raise ValueError
    except ValueError:
        print("Error: 'videoshape' must use the 'T,H,W' format, for example '10,256,256'.")
        return

    print("Preparing model initialization arguments (kwargs)...")
    # Rebuild the model with the same architecture parameters used during training.
    init_kwargs = {
   
        'encoder': Encoder,
        'decoder': Decoder,
        'adv': Adv,
        
        'msgbitnum': args.msgbitnum,
        'videoshape': videoshape, 
        'data_depth': args.data_depth,
        'hidden_size': args.hidden_size,
        
        'ghost_noise_layer': ghost_layer,
        'simswap_noise_layer': simswap_layer, 
        'mfs_noise_layer': mfs_layer,
        
        'verbose': False 
    }

    print(f"Loading model from {args.model_path}...")
    if not os.path.exists(args.model_path):
        print(f"Error: model file '{args.model_path}' was not found.")
        return
        
    try:
        model = GIFGAN.load(path=args.model_path, cuda=cuda_available, **init_kwargs)
    except Exception as e:
        print("\n--- [Model Loading Failed] ---")
        print(f"Error: {e}")
        print("This usually means that 'init_kwargs' does not match the training configuration.")
        print("Please check whether the hard-coded parameters are correct:")
        print(f"  msgbitnum:    {args.msgbitnum}")
        print(f"  videoshape:   {args.videoshape}")
        print(f"  data_depth:   {args.data_depth}")
        print(f"  hidden_size:  {args.hidden_size}")
        print("--------------------------\n")
        return

    model.encoder.eval()
    model.decoder.eval()
    model.adv.eval()
    print("Model loaded successfully and set to evaluation mode.")

    print(f"Loading validation data from {args.data_dir}...")
    try:
        # Validation data is loaded without shuffling so every sample is evaluated once.
        val_loader = CustomDataLoader(
            args.data_dir, 
            batch_size=args.batch_size, 
            shuffle=False, # No shuffling is needed during evaluation.
            drop_last=False # Evaluate all samples.
        )
        print(f"Data loader initialized successfully.")
    except Exception as e:
        print(f"Error: failed to initialize CustomDataLoader: {e}")
        print(f"Please check whether 'loader.py' and the data_dir path '{args.data_dir}' are correct.")
        return

    all_results = []
    metric_keys = [
        'val.encoder_mse', 'val.decoder_loss', 'val.psnr',
        'val.ssim', 'val.lpips', 'val.decoder_ber'
    ]

    # Run the same checkpoint against every configured noise and collect averaged metrics.
    for noise_name, noise_id in noise_map.items():
        print(f"\n--- Testing noise: {noise_name} (ID: {noise_id}) ---")
        
        current_metrics_dict = defaultdict(list)
        
        model._validate(
            val_loader,
            current_metrics_dict,
            choose=noise_id,
            epoch=1,       
            total_epochs=1
        )
        
        avg_results = {'noise_name': noise_name, 'noise_id': noise_id}
        print(f"Results for {noise_name}:")
        for key in metric_keys:
            if key in current_metrics_dict and len(current_metrics_dict[key]) > 0:
                mean_val = np.mean(current_metrics_dict[key])
                avg_results[key] = mean_val
                print(f"  {key}: {mean_val:.6f}")
            else:
                avg_results[key] = np.nan
                print(f"  {key}: N/A (not collected)")
        
        all_results.append(avg_results)


    print(f"\n--- Testing completed. Saving results to {args.results_file} ---")
    if not all_results:
        print("No results were collected.")
        return
        
    header = all_results[0].keys()
    
    try:
        with open(args.results_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
            writer.writerows(all_results)
        print(f"Results saved successfully to {os.path.abspath(args.results_file)}")
    except IOError as e:
        print(f"Failed to save CSV file: {e}")


def main():
    class Args:
        pass
    
    # Main evaluation configuration. Update these paths and parameters for a new checkpoint.
    args = Args()
    args.model_path = "/home/checkpoint/epoch_44.pth" 
    args.data_dir = '/home/datasets/new_test'
    args.source_face = '/home/datasets/sourceface/Iron_man.jpg'
    args.msgbitnum = 128
    args.videoshape = "10,256,256"
    args.data_depth = 10
    args.hidden_size = 64
    args.batch_size = 8
    args.results_file = 'epoch_40_ablation_test_results.csv' 
    

    print("--- [Configuration] ---")
    print(f"Model path: {args.model_path}")
    print(f"Data directory: {args.data_dir}")
    print(f"Shape: {args.videoshape}")
    print(f"Results file: {args.results_file}")
    print("--------------")

    # Run the test directly.
    run_test(args)

if __name__ == "__main__":
    main()
