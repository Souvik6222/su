# Assistive Navigation System

A real-time Python application designed to assist visually impaired users by detecting objects and providing voice guidance.

## Features
- **Real-time Detection**: Uses YOLOv8-nano for fast, offline object detection.
- **Voice Guidance**: Announces objects, their distance ("Near", "Very Close"), and direction ("Left", "Right", "Center").
- **Safety First**: Prioritizes "Very Close" obstacles and includes a cooldown system to avoid repetitive alerts.
- **Performance**: Threaded audio engine ensures the camera feed never lags while speaking.

## Requirements
- Python 3.8+
- Webcam

## Installation
Dependencies should be installed automatically, but if not:
```bash
pip install -r requirements.txt
```

## Usage
Run the main script:
```bash
python main.py
```

- Press **'q'** to exit the application.
- The first run will automatically download the `yolov8n.pt` model (approx 6MB).

## Customization
- **Audio Cooldown**: Edit `main.py` -> `voice = VoiceAnnouncer(cooldown=4.0)` to change how often alerts repeat.
- **Detection Sensitivity**: Edit `detector.py` -> `conf=0.5` to change detection threshold.
