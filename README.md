# Hand Tracking System

A real-time hand tracking application using MediaPipe and OpenCV that detects hand landmarks and counts fingers.

## Features

- Real-time hand detection and tracking
- Supports up to 2 hands simultaneously
- Finger counting for both left and right hands
- Visual hand skeleton overlay
- Automatic model download on first run

## Requirements

- Python 3.12 or compatible version
- Webcam

## Installation

1. Clone this repository:
```bash
git clone <your-repo-url>
cd air-drawing-system
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the hand tracking application:
```bash
python hand_tracking.py
```

- The application will automatically download the MediaPipe hand landmark model on first run
- Press **ESC** to exit

## How It Works

The application uses:
- **MediaPipe Hand Landmarker**: For detecting 21 hand landmarks per hand
- **OpenCV**: For webcam capture and visualization
- **Custom finger counting algorithm**: Analyzes landmark positions to count extended fingers

## Project Structure

```
.
├── hand_tracking.py      # Main hand tracking application
├── air_draw.py          # (Future) Air drawing functionality
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Future Enhancements

- Air drawing with finger gestures
- Gesture recognition for controls
- Save/load drawings
- Color selection
- Multiple drawing modes

## License

MIT License

## Acknowledgments

- [MediaPipe](https://developers.google.com/mediapipe) by Google
- [OpenCV](https://opencv.org/)
