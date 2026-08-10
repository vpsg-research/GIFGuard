

import torch
import torch.nn as nn
from torchvision.models import vgg19

class VGG_Model(nn.Module):
    
    def __init__(self, features_layer, resize=False): 
        super(VGG_Model, self).__init__()
        
        vgg_features = vgg19(pretrained=True).features
        self.features_layer_indices = sorted([int(x) for x in features_layer])
    
        last_layer_index = self.features_layer_indices[-1]
        self.features = nn.Sequential(*list(vgg_features.children())[:last_layer_index + 1])
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
       
        feature_maps = {}
       
        for name, layer in self.features._modules.items():
            
            x = layer(x)
            layer_index = int(name)
            if layer_index in self.features_layer_indices:
                feature_maps[name] = x
        
        return feature_maps