#!/usr/bin/env python3
"""
Camera setup and permission helper for ASL detection
"""

import cv2
import sys

def check_camera_access():
    """Check if camera is accessible"""
    print("🔍 Checking camera access...")
    
    # Try to initialize camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Camera is not accessible")
        print("\n📋 Troubleshooting steps:")
        print("1. Make sure your camera is connected and working")
        print("2. Check if another application is using the camera")
        print("3. On macOS, grant camera permission to Terminal/Python:")
        print("   - Go to System Preferences > Security & Privacy > Privacy > Camera")
        print("   - Add Terminal or your Python IDE to the list")
        print("4. Try running the app again after granting permissions")
        return False
    
    # Test if we can read a frame
    ret, frame = cap.read()
    if not ret:
        print("❌ Camera initialized but cannot read frames")
        cap.release()
        return False
    
    print("✅ Camera is accessible and working!")
    print(f"   Camera resolution: {frame.shape[1]}x{frame.shape[0]}")
    
    cap.release()
    return True

def test_camera_preview():
    """Test camera with a preview window"""
    print("\n📹 Testing camera preview (press 'q' to quit)...")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Cannot open camera for preview")
        return False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Add text overlay
        cv2.putText(frame, "Camera Test - Press 'q' to quit", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("Camera Test", frame)
        
        # Break on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Camera preview test completed")
    return True

if __name__ == "__main__":
    print("📷 ASL Detection Camera Setup")
    print("=" * 35)
    
    if check_camera_access():
        print("\n🎉 Camera is ready for ASL detection!")
        
        # Ask if user wants to test preview
        try:
            response = input("\nWould you like to test camera preview? (y/n): ").lower()
            if response in ['y', 'yes']:
                test_camera_preview()
        except KeyboardInterrupt:
            print("\n👋 Setup cancelled by user")
    else:
        print("\n⚠️  Please fix camera issues before running ASL detection")
        sys.exit(1)
