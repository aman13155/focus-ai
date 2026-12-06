# FOCUS AI – Fetal Ultrasound Segmentation

A deep learning web application for automated cardiac and thorax segmentation in fetal ultrasound images using DeepLabV3 with a ResNet-50 backbone.

## Overview

FOCUS AI provides an interactive interface for segmenting fetal ultrasound images into two anatomical regions:

- **Cardiac Region:** Identified in red.
- **Thorax Region:** Identified in green.
- **Overlay Visualization:** Displays segmentation predictions over the original ultrasound image.

The application allows users to upload an ultrasound image and visualize the model's segmentation results.

## Model

- Architecture: DeepLabV3 – ResNet-50
- Framework: PyTorch
- Task: Multi-label semantic segmentation
- Output channels:
  - Channel 0 – Cardiac
  - Channel 1 – Thorax
- Activation: Sigmoid
- Threshold: 0.5

## Features

- Upload fetal ultrasound images
- Automated cardiac segmentation
- Automated thorax segmentation
- Colored segmentation masks
- Combined overlay visualization
- Downloadable prediction images
- Responsive web interface

## Technology Stack

- Python
- PyTorch
- Torchvision
- FastAPI
- HTML
- CSS
- JavaScript
- Render

## Project Structure

```text
focus-ai/
├── main.py
├── index.html
├── model.pth
├── requirements.txt
├── Dockerfile
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/aman13155/focus-ai.git
cd focus-ai
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Locally

```bash
uvicorn main:app --host 0.0.0.0 --port 7860
```

Open:

http://localhost:7860

## Deployment

The application can be deployed using Render with Docker.

Configure the model checkpoint path:

```text
MODEL_PATH=/app/model.pth
```

Start command:

```bash
uvicorn main:app --host 0.0.0.0 --port 7860 --workers 1
```

## Dataset

The model was developed using the FOCUS fetal cardiac ultrasound dataset.

Dataset: [FOCUS – Four-chamber Ultrasound Image Dataset for Fetal Cardiac Biometric Measurement](https://zenodo.org/)

## Disclaimer

This project is intended for research and educational purposes only. It is not a medical diagnostic system and should not be used for clinical decision-making.

