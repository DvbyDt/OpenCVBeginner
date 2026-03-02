import cv2

# Create a VideoCapture object to access the webcam (0 is the default camera)
cap = cv2.VideoCapture(0)

# Check if the camera is opened successfully
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    
    # If frame is read correctly, ret is True
    if not ret:
        print("Error: Could not read frame")
        break
    
    # Display the frame
    cv2.imshow('Webcam Feed', frame)
    
    # Check for key press (X key or ESC key to close)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('x') or key == ord('X') or key == 27:  # 27 is ESC
        break

# Release the capture object and close all windows
cap.release()
cv2.destroyAllWindows()
