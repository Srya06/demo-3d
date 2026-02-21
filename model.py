import torch
import torch.nn as nn
import torch.nn.functional as F

class ShapeCompletionNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Encoder: 2D image to latent representation
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), 
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), 
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), 
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        # Calculate the correct dimensions
        self.fc_input_size = 256 * 4 * 4
        self.fc_output_size = 128 * 8 * 8 * 8
        
        # Fully connected layer to bridge 2D and 3D
        self.fc = nn.Linear(self.fc_input_size, self.fc_output_size)
        
        # 3D Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(128, 64, 4, stride=2, padding=1), 
            nn.ReLU(),
            nn.ConvTranspose3d(64, 32, 4, stride=2, padding=1), 
            nn.ReLU(),
            nn.Conv3d(32, 1, 3, padding=1), 
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x is 2D image: (batch, 3, H, W)
        batch_size = x.size(0)
        
        # Encode 2D image
        x = self.image_encoder(x)  # (batch, 256, 4, 4)
        
        # Flatten using reshape instead of view
        x = x.reshape(batch_size, -1)  # (batch, 256*4*4)
        
        # Fully connected to 3D latent
        x = self.fc(x)  # (batch, 128*8*8*8)
        x = x.reshape(batch_size, 128, 8, 8, 8)  # (batch, 128, 8, 8, 8)
        
        # Decode to 3D voxel grid
        x = self.decoder(x)  # (batch, 1, 32, 32, 32)
        
        return x