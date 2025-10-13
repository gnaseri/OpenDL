#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import torch 
from torchvision.transforms import ToPILImage
import torchvision.transforms as transforms

def infer_model_input_channels_after_transform(transform, input_channels=3, image_size=224):
    dummy_input = torch.zeros(input_channels, image_size, image_size)
    pil_image = transforms.ToPILImage()(dummy_input)
    output_tensor = transform(pil_image)
    return output_tensor.shape[0]

