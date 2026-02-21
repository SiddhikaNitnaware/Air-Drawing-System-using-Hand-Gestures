# 🎨 Air Drawing System - Virtual Whiteboard

A professional real-time air drawing application using hand gestures. Draw, erase, and create art in the air using just your webcam and hand movements!

![Python](https://img.shields.io/badge/Python-3.12-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-green)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-red)

## ✨ Features

### 🖊️ Drawing Modes
- **Draw Mode**: Raise 1 finger (index) to draw smooth lines
- **Eraser Mode**: Raise all 5 fingers to erase
- **Color Selection**: Raise 2 fingers to cycle through colors 
- **Ready Mode**: Other finger positions for navigation without drawing

### 🎨 Professional Features
- **10 Color Palette**: Blue, Green, Red, Yellow, Orange, Purple, Cyan, Magenta, Black, White
- **Smooth Line Drawing**: Advanced smoothing algorithm for professional-looking lines
- **Smart Drawing Control**: Lines only draw when continuously in draw mode (prevents unwanted strokes between letters)
- **Visual Cursor**: Real-time cursor showing current mode and color
- **Interactive UI**: Color palette and mode indicators
- **Save Drawings**: Export your artwork as PNG images
- **Toggle UI**: Hide/show interface for distraction-free drawing
- **Clear Canvas**: Quick canvas reset

### 🎯 Technical Highlights
- Real-time hand landmark detection (21 points per hand)
- Anti-jitter smoothing for stable drawing
- High-resolution support (1280x720)
- Optimized performance (~30 FPS)
- Automatic model download on first run

## 📋 Requirements

- Python 3.12 or compatible version
- Webcam
- Windows/Linux/MacOS

## 🚀 Installation

1. Clone this repository:
```bash
git clone https://github.com/SiddhikaNitnaware/Air-Drawing-System-using-Hand-Gestures.git
cd Air-Drawing-System-using-Hand-Gestures
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## 🎮 Usage

Run the application:
```bash
python hand_tracking.py
```

### Controls

| Gesture | Action |
|---------|--------|
| ✏️ 1 Finger (Index) | Draw mode - Create smooth lines |
| 🧹 5 Fingers | Eraser mode - Remove drawings |
| 🎨 2 Fingers | Change color - Cycle through palette |
| 🗑️ Press 'C' | Clear entire canvas |
| 💾 Press 'S' | Save drawing as PNG |
| 👁️ Press 'H' | Toggle UI visibility |
| ❌ Press ESC | Exit application |

## 🎨 Color Palette

The system includes 10 vibrant colors:
- Blue (Default)
- Green
- Red
- Yellow
- Orange
- Purple
- Cyan
- Magenta
- Black
- White

## 🛠️ How It Works

1. **Hand Detection**: MediaPipe detects 21 hand landmarks in real-time
2. **Finger Counting**: Algorithm counts extended fingers to determine mode
3. **Smoothing**: 5-frame buffer smooths hand movements for clean lines
4. **Drawing Logic**: Only draws continuous lines when in draw mode (prevents strokes between letters)
5. **Canvas Overlay**: Transparent overlay merges drawings with video feed

## 📁 Project Structure

```
.
├── hand_tracking.py      # Main application with all features
├── air_draw.py          # Legacy file
├── requirements.txt     # Python dependencies
├── README.md           # Documentation
└── hand_landmarker.task # MediaPipe model (auto-downloaded)
```

## 🎯 Use Cases

- **Education**: Virtual teaching and presentations
- **Art**: Digital air painting and sketching
- **Presentations**: Interactive whiteboard for meetings
- **Fun**: Creative expression and entertainment
- **Accessibility**: Touchless drawing interface

## 🔧 Customization

You can easily customize:
- Drawing thickness: Modify `draw_thickness` variable
- Eraser size: Adjust `eraser_thickness` variable
- Colors: Add/modify colors in the `colors` dictionary
- Smoothing: Change `smoothing_buffer` maxlen for more/less smoothing
- Resolution: Adjust `cap.set(3, width)` and `cap.set(4, height)`

## 🐛 Troubleshooting

**Issue**: Lines are jittery
- Solution: Increase smoothing buffer size or improve lighting

**Issue**: Hand not detected
- Solution: Ensure good lighting and clear hand visibility

**Issue**: Drawing between letters
- Solution: Lift your finger completely or switch to ready mode (3-4 fingers)

**Issue**: Webcam not found
- Solution: Check camera permissions and connections

## 🚀 Future Enhancements

- [ ] Shape recognition (circles, squares, triangles)
- [ ] Undo/Redo functionality
- [ ] Multiple brush styles
- [ ] Background templates
- [ ] Two-hand support for advanced gestures
- [ ] Recording and playback
- [ ] Text recognition

## 📝 License

MIT License - Feel free to use and modify!

## 🙏 Acknowledgments

- [MediaPipe](https://developers.google.com/mediapipe) by Google - Hand tracking technology
- [OpenCV](https://opencv.org/) - Computer vision library
- [NumPy](https://numpy.org/) - Numerical computing

## 👨‍💻 Author

**Siddhika Nitnaware**
- GitHub: [@SiddhikaNitnaware](https://github.com/SiddhikaNitnaware)

## ⭐ Show Your Support

Give a ⭐️ if you like this project!

---

Made with ❤️ and Python
