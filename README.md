# Car Speed Detector

## Project Overview
- **Purpose:**  
  Detect cars in a video, track their movement across user-defined entry and exit lines, and calculate their speed based on the time taken to travel a known distance.

- **How it works:**  
  1. User sets entry and exit lines on the video.
  2. The system detects cars in each frame using a deep learning model.
  3. Each car is tracked as it moves through the frame.
  4. When a car crosses the entry line, the entry time is recorded.
  5. When the same car crosses the exit line, the exit time is recorded.
  6. Speed is calculated using the known distance between lines and the time taken.
  7. The speed is displayed under the car’s bounding box and saved to a text file.

## AI & Model Details
- **Type of AI:**  
  Deep learning-based object detection.

- **Model Used:**  
  YOLOv4-tiny (You Only Look Once, version 4, tiny variant) for fast, real-time detection.

- **Weights and Config:**  
  - Pre-trained on the COCO dataset (80 classes, including cars).
  - Uses `yolov4-tiny.cfg`, `yolov4-tiny.weights`, and `coco.names` files.

- **Why YOLOv4-tiny?**  
  - Balances speed and accuracy.
  - Suitable for real-time applications on standard hardware.

## Technical Highlights
- **Detection:**  
  Only cars are detected and tracked (other objects are ignored).
- **Tracking:**  
  Simple centroid-based tracking with smoothing to handle missed detections.
- **Speed Calculation:**  
  Uses the formula:  
  `speed = (distance / time) * 3.6` (to convert m/s to km/h)
- **User Interaction:**  
  Entry and exit lines are set interactively with mouse clicks.
- **Output:**  
  - Bounding boxes and speed displayed on video.
  - Each car’s speed is saved to `car_speeds.txt`.

## Things to Mention
- Can be adapted for different distances, camera angles, or detection classes.
- Works in real time, but accuracy depends on video quality and camera placement.
- Uses OpenCV for video processing and display.
- Can be extended with more advanced tracking (e.g., SORT, DeepSORT) for crowded scenes.

# Car Speed Detector

This project implements a car detection and speed calculation application using a Single Shot Detector (SSD) model. The application processes video input to detect cars and calculates their speeds based on the Euclidean distance between predefined entry and exit points.

## Project Structure

```
car-speed-detector
├── src
│   ├── main.py               # Entry point of the application
│   ├── detector
│   │   ├── ssd_model.py      # SSD model for car detection
│   │   └── utils.py          # Utility functions for frame processing
│   ├── tracking
│   │   └── speed_calculator.py # Speed calculation logic
│   └── config.py             # Configuration settings
├── requirements.txt           # Project dependencies
├── README.md                  # Project documentation
└── .gitignore                 # Files to ignore in version control
```

## Setup Instructions

1. Clone the repository:
   ```
   git clone <repository-url>
   cd car-speed-detector
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Configure the application settings in `src/config.py` as needed, including model paths and video source.

## Usage

To run the application, execute the following command:
```
python src/main.py
```

The application will start processing the video input, detecting cars, and calculating their speeds based on the defined entry and exit points.

## Examples

- Ensure that the video source is correctly set in the configuration file.
- Adjust the parameters for speed calculation to fit your specific use case.

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue for any suggestions or improvements.