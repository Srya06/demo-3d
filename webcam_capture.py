import cv2
import numpy as np
import os
from datetime import datetime

class WebcamCapture:
    def __init__(self):
        self.camera = None
        self.output_dir = "demo_input"
        
        # Create output directory if it doesn't exist
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
    
    def start_camera(self):
        """Initialize and start the webcam"""
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            raise Exception("Could not open webcam")
        
        print("Webcam started successfully!")
        return True
    
    def capture_image(self):
        """Capture a single image from webcam"""
        if self.camera is None:
            self.start_camera()
        
        ret, frame = self.camera.read()
        if not ret:
            raise Exception("Failed to capture image")
        
        return frame
    
    def save_image(self, image, filename=None):
        """Save captured image to disk"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"capture_{timestamp}.jpg"
        
        filepath = os.path.join(self.output_dir, filename)
        cv2.imwrite(filepath, image)
        print(f"Image saved to: {filepath}")
        return filepath
    
    def release(self):
        """Release the camera"""
        if self.camera is not None:
            self.camera.release()
        cv2.destroyAllWindows()

def main():
    """Interactive webcam capture function"""
    capturer = WebcamCapture()
    
    try:
        capturer.start_camera()
        
        while True:
            # Capture frame
            frame = capturer.capture_image()
            
            # Add instructions to frame
            display_frame = frame.copy()
            cv2.putText(display_frame, "Press SPACE to capture, ESC to exit", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Show the frame
            cv2.imshow("3D Reconstruction - Webcam Capture", display_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == 32:  # SPACE key
                # Save the captured image
                filepath = capturer.save_image(frame)
                print(f"Image captured! Ready for 3D reconstruction.")
                print(f"Run: python reconstruct_from_image.py {filepath}")
                break
            elif key == 27:  # ESC key
                print("Capture cancelled")
                break
    
    finally:
        capturer.release()

if __name__ == "__main__":
    main()