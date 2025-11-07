import cv2
import numpy as np
import argparse
import time
from ultralytics import YOLO
from tracker import CentroidTracker
import os

# COCO class names
COCO_NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
    'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush'
]

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='AI-powered Footfall Counter System')
    parser.add_argument('--source', type=str, default='0', help='Video file path or webcam index (default: 0)')
    parser.add_argument('--save', action='store_true', help='Flag to save output video')
    parser.add_argument('--line-position', type=float, default=0.5, help='Position of counting line (default: 0.5)')
    parser.add_argument('--model', type=str, default='yolov8n.pt', help='YOLO model name (default: yolov8n.pt)')
    parser.add_argument('--confidence', type=float, default=0.4, help='Minimum confidence threshold (default: 0.4)')
    
    args = parser.parse_args()
    
    # Initialize YOLO model
    model = YOLO(args.model)
    
    # Initialize centroid tracker
    tracker = CentroidTracker(max_disappeared=30)
    
    # Open video source
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
    else:
        cap = cv2.VideoCapture(args.source)
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Define counting line
    line_y = int(frame_height * args.line_position)
    
    # Initialize counters
    total_in = 0
    total_out = 0
    counted_ids = set()
    
    # Initialize video writer if saving
    out = None
    if args.save:
        # Ensure outputs directory exists
        os.makedirs('outputs', exist_ok=True)
        
        # Try different codecs for better compatibility
        fourcc_options = [
            cv2.VideoWriter_fourcc(*'mp4v'),  # MP4 codec
            cv2.VideoWriter_fourcc(*'XVID'),  # XVID codec
            cv2.VideoWriter_fourcc(*'MJPG'),  # Motion JPEG codec
            cv2.VideoWriter_fourcc(*'DIVX')   # DIVX codec
        ]
        
        for fourcc in fourcc_options:
            out = cv2.VideoWriter('outputs/output.mp4', fourcc, fps, (frame_width, frame_height))
            if out.isOpened():
                print(f"Successfully opened video writer with codec: {fourcc}")
                break
            else:
                print(f"Failed to open video writer with codec: {fourcc}")
        
        if not out.isOpened():
            print("Error: Could not open video writer with any codec. Check codec support and file path.")
            args.save = False  # Disable saving if we can't open the writer
    else:
        out = None
    
    # Store previous positions for each object
    previous_positions = {}
    
    # Start time for execution time calculation
    start_time = time.time()
    
    # Process video frames
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Start frame timer for FPS calculation
        frame_start_time = time.time()
        
        # Run YOLO detection
        results = model(frame, conf=args.confidence)
        detections = results[0].boxes
        
        # Extract person detections
        person_boxes = []
        if detections is not None and len(detections) > 0:
            for i in range(len(detections)):
                # Get class id and confidence
                class_id = int(detections.cls[i])
                confidence = float(detections.conf[i])
                
                # Only process person class (COCO class ID = 0)
                if class_id == 0:  # person class
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = map(int, detections.xyxy[i])
                    person_boxes.append([x1, y1, x2, y2])
        
        # Update tracker
        objects = tracker.update(person_boxes)
        
        # Draw counting line
        cv2.line(frame, (0, line_y), (frame_width, line_y), (0, 0, 255), 2)
        
        # Process tracked objects
        for (object_id, centroid) in objects.items():
            # Draw bounding box and ID
            # Find the bounding box for this object
            x1, y1, x2, y2 = 0, 0, 0, 0
            for box in person_boxes:
                bx1, by1, bx2, by2 = box
                box_centroid_x = (bx1 + bx2) // 2
                box_centroid_y = (by1 + by2) // 2
                if abs(box_centroid_x - centroid[0]) < 20 and abs(box_centroid_y - centroid[1]) < 20:
                    x1, y1, x2, y2 = bx1, by1, bx2, by2
                    break
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw centroid
            cv2.circle(frame, (centroid[0], centroid[1]), 4, (0, 0, 255), -1)
            
            # Draw ID
            cv2.putText(frame, f'ID: {object_id}', (centroid[0] - 10, centroid[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Counting logic
            # Check if we have a previous position for this object
            if object_id in previous_positions:
                prev_y = previous_positions[object_id][1]
                curr_y = centroid[1]
                
                # Check if object crossed the line
                if object_id not in counted_ids:
                    # Check for entry (from above to below)
                    if prev_y < line_y and curr_y >= line_y:
                        total_in += 1
                        counted_ids.add(object_id)
                    # Check for exit (from below to above)
                    elif prev_y > line_y and curr_y <= line_y:
                        total_out += 1
                        counted_ids.add(object_id)
            
            # Update previous position
            previous_positions[object_id] = (centroid[0], centroid[1])
        
        # Calculate FPS
        frame_end_time = time.time()
        fps_current = 1.0 / (frame_end_time - frame_start_time) if (frame_end_time - frame_start_time) > 0 else 0
        
        # Display counters
        cv2.putText(frame, f'IN: {total_in}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'OUT: {total_out}', (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'CURRENT: {total_in - total_out}', (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'FPS: {fps_current:.2f}', (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Save frame if requested
        if args.save and out is not None:
            out.write(frame)
        
        # Display frame
        cv2.imshow('Footfall Counter', frame)
        
        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()
    
    # Calculate execution time
    end_time = time.time()
    execution_time = end_time - start_time
    
    # Print summary
    print(f"Total Entered: {total_in}")
    print(f"Total Exited: {total_out}")
    print(f"Execution Time: {execution_time:.2f} seconds")

if __name__ == "__main__":
    main()