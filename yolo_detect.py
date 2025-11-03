"""Simple YOLO webcam detection script.

This script uses the Ultralytics YOLO library to detect objects using your .pt model and a webcam.

Usage:
  python yolo_detect.py --model /path/to/your_model.pt

Requirements:
  pip install ultralytics opencv-python
"""

import cv2
from ultralytics import YOLO

def run_webcam(model_path):
    # Load the YOLO model
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Error: Could not open the webcam.")
        return

    print("Press 'q' to quit the webcam.")

    while True:
        ret, frame = camera.read()
        if not ret:
            print("Error: Could not read a frame from the webcam.")
            break

        results = model(frame)

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])  
            confidence = box.conf[0] 
            class_id = int(box.cls[0])
            label = f"{model.names[class_id]} {confidence:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.imshow("Webcam Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()

def main():
    model_path = input("Enter the path to your YOLO model (.pt file): ")
    run_webcam(model_path)

if __name__ == "__main__":
    main()