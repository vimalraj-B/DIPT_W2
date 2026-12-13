# Workshop 2 : Object detection using web camera
### Developed By : VIMALRAJ B
### Register Number : 212224230304
### AIM :
To develop a real-time object detection system using a webcam with the YOLOv8 model in Python and OpenCV.
### PROCEDURE :
1. Import the required libraries such as YOLO, OpenCV, Matplotlib, and IPython.
2. Load the pre-trained YOLOv8 model using YOLO("yolov8n.pt").
3. Open the webcam using cv2.VideoCapture(0).
4. Check whether the webcam is successfully opened.
5. Capture video frames continuously from the webcam.
6. Pass each captured frame to the YOLO model for object detection.
7. Set the confidence threshold to 0.60 to filter detections.
8. Draw bounding boxes and object labels on the detected objects.
9. Convert the image from BGR to RGB format for displaying.
10. Display the detected objects in real time.
11. Stop the webcam capture when the required exit condition is met.

### Program :

```
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
from IPython.display import clear_output
# Load a more accurate YOLO model
model = YOLO("yolov8n.pt")
# Open webcam
cap = cv2.VideoCapture(0)
# Check if camera opened
if not cap.isOpened():
    print("Error: Could not open webcam.")
else:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame.")
            break

        # Perform object detection
        results = model(
            frame,
            conf=0.60,       
            verbose=False
        )

        # Draw bounding boxes and labels
        annotated_frame = results[0].plot()

        # Convert BGR to RGB for Matplotlib
        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        # Display in Jupyter
        clear_output(wait=True)
        plt.figure(figsize=(10, 8))
        plt.imshow(annotated_frame)
        plt.title("Real-Time Object Detection")
        plt.axis("off")
        plt.show()

# Release webcam
cap.release()
cv2.destroyAllWindows()
```
### Output : 
<img width="448" height="350" alt="Screenshot 2026-11-25 161307" src="https://github.com/user-attachments/assets/8afab534-b767-492d-a3d9-dca0e777f77a" />

### RESULT :
Thus, a real-time object detection system was successfully developed using the YOLOv8 model, Python, and OpenCV. The webcam captured live video, detected objects, and displayed their labels with bounding boxes.
