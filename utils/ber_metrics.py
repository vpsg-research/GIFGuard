import torch

def calculate_ber(decoded_bits, secret_bits):

    predicted_bits = (decoded_bits > 0.5).float()
    
    
    errors = torch.sum(torch.abs(predicted_bits - secret_bits))
    
   
    ber = errors / secret_bits.numel() 
    return ber.item()