import trimesh
import argparse
import os

def view_3d_model(filepath="outputs/reconstructed.obj"):
    """View a 3D model file"""
    if not os.path.exists(filepath):
        print(f"Error: File {filepath} not found!")
        print("Please run reconstruct_from_image.py first.")
        return
    
    print(f"Loading {filepath}...")
    mesh = trimesh.load(filepath)
    
    print("Displaying 3D model. Close the window to exit.")
    mesh.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="View 3D reconstructed model")
    parser.add_argument("file", nargs="?", default="outputs/reconstructed.obj",
                       help="Path to 3D model file")
    args = parser.parse_args()
    
    view_3d_model(args.file)