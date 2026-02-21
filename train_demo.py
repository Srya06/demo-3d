import torch
import torch.nn as nn
import numpy as np
from model import ShapeCompletionNet
import os

def create_training_data():
    """Create synthetic training data: 2D images to 3D cubes"""
    images = []
    voxels = []
    
    print("Creating synthetic training data...")
    
    for i in range(50):  # Create 50 training examples
        # Create random cube
        size = np.random.randint(8, 16)
        x = np.random.randint(0, 32 - size)
        y = np.random.randint(0, 32 - size)
        
        # Create 3D voxel (ground truth) - 32x32x32
        voxel = np.zeros((32, 32, 32))
        voxel[x:x+size, y:y+size, x:x+size] = 1  # Simple cube
        
        # Create corresponding 2D image - 128x128x3
        image = np.zeros((128, 128, 3), dtype=np.float32)
        # Draw a square representing the cube
        scale = 4  # Scale factor from 32 to 128
        x1, y1 = x * scale, y * scale
        x2, y2 = (x + size) * scale, (y + size) * scale
        image[x1:x2, y1:y2, :] = 1.0  # White square
        
        images.append(image)
        voxels.append(voxel)
        
        if i % 10 == 0:
            print(f"Created {i} samples...")
    
    return np.array(images), np.array(voxels)

def train():
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create model
    model = ShapeCompletionNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCELoss()
    
    # Create training data
    images, voxels = create_training_data()
    print(f"Training data shape - Images: {images.shape}, Voxels: {voxels.shape}")
    
    # Convert to tensors
    images = torch.tensor(images, dtype=torch.float32).permute(0, 3, 1, 2)
    voxels = torch.tensor(voxels, dtype=torch.float32).unsqueeze(1)
    
    print(f"Tensor shapes - Images: {images.shape}, Voxels: {voxels.shape}")
    
    # Training loop
    print("Starting training...")
    model.train()
    
    batch_size = 8
    num_epochs = 100
    
    for epoch in range(num_epochs):
        total_loss = 0
        num_batches = 0
        
        # Simple batch training
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i+batch_size].to(device)
            batch_voxels = voxels[i:i+batch_size].to(device)
            
            # Forward pass
            optimizer.zero_grad()
            pred = model(batch_images)
            loss = loss_fn(pred, batch_voxels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}/{num_epochs}, Loss: {avg_loss:.4f}")
    
    # Save model
    torch.save(model.state_dict(), "model.pth")
    print("✅ Training complete! Model saved as 'model.pth'")

if __name__ == "__main__":
    try:
        train()
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()