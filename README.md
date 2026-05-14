# Car Damage Detection using YOLOv8

Machine learning web app that detects and classifies car damage
(dents, scratches, broken parts) using YOLOv8 and CNNs.

## Tech Stack

Python, YOLOv8, CNN, Flask, HTML

## Features

- YOLOv8 object detection for multi-class damage classification
- CNN model trained on diverse vehicle damage dataset
- Flask web interface for real-time image upload and annotation
- Optimized inference pipeline for near real-time assessment

## Setup

```bash
pip install -r requirements.txt
python app.py
```

Then open `http://localhost:5000` and upload a vehicle image.

## Model Classes

| Class | Description |
|---|---|
| `dent` | Surface dents from impact |
| `scratch` | Paint scratches and scuffs |
| `broken_glass` | Cracked or shattered glass |
| `broken_light` | Damaged headlights/taillights |
| `flat_tire` | Tyre damage |
