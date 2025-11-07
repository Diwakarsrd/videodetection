# AI-powered Footfall Counter System

## Objective
This project implements an AI-powered footfall counter system that detects and counts people entering and exiting through a defined area in a video. It uses computer vision techniques to track individuals and count their movements across a virtual line.

## Project Description
The system leverages YOLOv8 for person detection and a custom centroid tracker for tracking individuals across video frames. It defines a counting line that separates entry from exit, and accurately counts people based on their crossing direction.

## Approach
The system follows a three-stage approach:
1. **Detection**: YOLOv8 detects people in each frame with high accuracy
2. **Tracking**: A centroid tracker assigns unique IDs to each person and follows their movement
3. **Counting**: A counting line determines if a person enters or exits based on their trajectory

## Features
- Real-time person detection using YOLOv8
- Person tracking with unique ID assignment
- Entry/exit counting across a defined line
- Configurable confidence threshold
- Support for both webcam and video file inputs
- Video output saving capability
- Real-time FPS display
- Execution time measurement

## Video Sources
This system can work with:
- Webcam (default)
- Video files (MP4, AVI, etc.)
- RTSP streams

## Setup & Installation

### Prerequisites
- Python 3.7+
- pip

### Installation Steps
1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd footfall-counter
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download YOLOv8 model (automatically done on first run):
   The system will automatically download the yolov8n.pt model on first execution.

## Usage

### Basic Usage
```bash
python main.py --source 0  # Use webcam
python main.py --source video.mp4  # Use video file
```

### Advanced Options
```bash
python main.py --source video.mp4 --save  # Save output video
python main.py --source video.mp4 --line-position 0.6  # Set counting line position
python main.py --source video.mp4 --model yolov8s.pt  # Use different YOLO model
python main.py --source video.mp4 --confidence 0.5  # Set confidence threshold
```

### Command Line Arguments
- `--source`: Video file path or webcam index (default: 0)
- `--save`: Flag to save output video
- `--line-position`: Position of counting line as fraction of frame height (default: 0.5)
- `--model`: YOLO model name (default: yolov8n.pt)
- `--confidence`: Minimum confidence threshold (default: 0.4)

## Output

### On-screen Display
- Bounding boxes around detected persons
- Unique IDs for each person
- Red counting line across the frame
- Real-time counters:
  - IN: Number of people who entered
  - OUT: Number of people who exited
  - CURRENT: Number of people currently in the area
  - FPS: Current frames per second

### Terminal Output
When the video ends, the system prints:
- Total Entered
- Total Exited
- Execution Time

### Saved Files
When `--save` flag is used:
- Processed video saved as `outputs/output.avi`

## Folder Structure
```
footfall-counter/
├── main.py               # Main script (detection, tracking, counting)
├── tracker.py            # Centroid tracker logic
├── utils.py              # Helper functions
├── requirements.txt      # Dependencies
├── README.md             # Documentation
├── sample_videos/        # Sample input videos (user to add)
└── outputs/              # Saved output videos
```

## Example Output
When running the system, you'll see:
1. A window displaying the video with annotations
2. Bounding boxes around detected people
3. Unique IDs for each person
4. A red line across the frame (counting line)
5. Real-time counters in the top-left corner
6. FPS display

At the end of processing:
```
Total Entered: 3
Total Exited: 2
Execution Time: 15.75 seconds
```

Example console output during processing:
```
Person 1 entered at frame 45
Person 2 entered at frame 68
Person 1 exited at frame 102
Person 3 entered at frame 125
Person 2 exited at frame 180
Total Entered: 3
Total Exited: 2
Execution Time: 15.75 seconds
```

## Dependencies
- ultralytics: For YOLOv8 object detection
- opencv-python: For computer vision operations
- numpy: For numerical computations
- scipy: For distance calculations in tracking

## Optional Improvements

### CSV Logging
Extend the system to log each "IN" or "OUT" event with timestamp, object ID, and frame number into a file log.csv.

### DeepSORT Integration
Replace the centroid tracker with DeepSORT for smoother multi-person tracking and more accurate ID assignment during occlusions.

### Dashboard Visualization
Build a Streamlit dashboard that shows live video, entry/exit counts, and a chart of total people inside over time.

### Heatmap Visualization
Add a small heatmap showing foot traffic zones to identify high-traffic areas.

## Notes for Developers
- Code follows PEP8 conventions for readability
- Modular design with clear separation of concerns
- Well-commented for academic and educational use
- Easy to extend with additional features
- Designed for both real-time and batch processing scenarios

## Running the System
The system can be run with a single command:
```bash
python main.py --source video.mp4 --save
```

This will process the video, display the annotated output in real-time, and save the processed video to the outputs folder.