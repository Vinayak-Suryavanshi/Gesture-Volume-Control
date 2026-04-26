# Gesture Volume Control: Neo Tokyo 🎛️

<p align="center">
  <img src="demo.webp" alt="Gesture Volume Neo Tokyo UI Demo" width="600"/>
</p>

Control your system volume using hand gestures via your webcam with a sleek, futuristic Cyberpunk UI!

## Features
- **Neon Cyberpunk Interface:** Dynamic gradients, target reticles, and live audio waveforms.
- **Real-time hand tracking:** Powered by MediaPipe.
- **Gesture State Machine:** Smooth, lock-free volume transitions (Fist to Toggle, Point to Adjust, Palm to Recalibrate).
- **Auto-Calibration:** Adapts dynamically to your hand's position frame to frame.
- **Graceful Error Handling:** Warns if the camera is starting up or in use by another app.

## Tech Stack
- Python
- OpenCV
- MediaPipe
- PyQt5 (Custom UI)
- Pycaw (Windows Audio Backend)

## Installation

```bash
git clone https://github.com/your-username/gesture-volume-control.git
cd gesture-volume-control

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
python main.py
```