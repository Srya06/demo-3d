import torch
import numpy as np
import cv2
import sys
import os
from model import ShapeCompletionNet
from skimage import measure
import trimesh
from PIL import Image
import torchvision.transforms as transforms

class ImageTo3D:
    def __init__(self, model_path="model.pth"):
        print("Loading AI model...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ShapeCompletionNet().to(self.device)
        
        # Load trained weights if they exist
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        else:
            print("Warning: No trained model found. Using untrained model.")
        
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def preprocess_image(self, image_path):
        """Load and preprocess the captured image"""
        # Read image
        if isinstance(image_path, str):
            image = Image.open(image_path).convert('RGB')
        else:
            # If it's a numpy array (from webcam)
            image = Image.fromarray(cv2.cvtColor(image_path, cv2.COLOR_BGR2RGB))
        
        # Transform
        image_tensor = self.transform(image).unsqueeze(0)  # Add batch dimension
        return image_tensor.to(self.device)
    
    def reconstruct(self, image_tensor):
        """Generate 3D voxel grid from image"""
        with torch.no_grad():
            voxel_grid = self.model(image_tensor)
        return voxel_grid.cpu().numpy()[0, 0]
    
    def save_as_mesh(self, voxel_grid, output_path="outputs/reconstructed.obj"):
        """Convert voxel grid to mesh and save"""
        # Create output directory
        os.makedirs("outputs", exist_ok=True)
        
        # Apply marching cubes
        verts, faces, _, _ = measure.marching_cubes(voxel_grid, level=0.5)
        
        # Create and save mesh
        mesh = trimesh.Trimesh(verts, faces)
        mesh.export(output_path)
        print(f"3D model saved to: {output_path}")
        return mesh

def main():
    # Check if image path is provided
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        # Use default or capture new
        print("No image provided. Capturing from webcam...")
        import webcam_capture
        capturer = webcam_capture.WebcamCapture()
        capturer.start_camera()
        
        print("Press SPACE to capture image for 3D reconstruction")
        while True:
            frame = capturer.capture_image()
            cv2.imshow("Press SPACE to capture", frame)
            if cv2.waitKey(1) & 0xFF == 32:  # SPACE key
                image_path = capturer.save_image(frame, "reconstruction_input.jpg")
                break
        
        capturer.release()
    
    # Initialize reconstructor
    reconstructor = ImageTo3D()
    
    # Preprocess image
    print("Processing image...")
    image_tensor = reconstructor.preprocess_image(image_path)
    
    # Generate 3D model
    print("Generating 3D model from image...")
    voxel_grid = reconstructor.reconstruct(image_tensor)
    
    # Save as mesh
    mesh = reconstructor.save_as_mesh(voxel_grid)
    
    print("Reconstruction complete!")
    
    # Ask if user wants to view
    response = input("View the 3D model now? (y/n): ")
    if response.lower() == 'y':
        mesh.show()

if __name__ == "__main__":
    main()