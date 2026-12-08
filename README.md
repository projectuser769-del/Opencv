# Gesture-to-Speech AI

An AI-powered gesture recognition and communication system that converts human hand gestures into meaningful text and speech using computer vision, machine learning, and natural language processing.

## Overview

Gesture-to-Speech AI aims to bridge communication gaps by interpreting hand gestures through a webcam and translating them into understandable language and spoken output.

The system combines computer vision, hand landmark extraction, machine learning classification, NLP-based sentence construction, and speech synthesis.

## System Architecture

```text
             WEBCAM
                |
                v
           OPENCV
       Video Frame Capture
                |
                v
           MEDIAPIPE
        Hand Landmark Detection
                |
                v
          ML CLASSIFIER
        Gesture Recognition
                |
          +-----+-----+
          |           |
          v           v
         NLP       TEXT OUTPUT
          |           |
          v           |
    SENTENCE BUILDER <+
          |
          v
     TEXT-TO-SPEECH
          |
          v
       AUDIO OUTPUT
```

## Core Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Video processing |
| MediaPipe | Hand landmark detection |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning |
| NLP | Sentence construction |
| pyttsx3 | Text-to-speech |

## Current Features

- Live webcam input
- Real-time hand detection
- Hand landmark extraction
- Custom gesture dataset collection
- Static gesture classification
- Text generation
- Basic sentence construction
- Speech synthesis

## Project Status

**Development stage:** Early prototype

This project currently focuses on static hand gesture recognition. Dynamic gestures, advanced NLP, and complete sign-language translation are future development goals.

## Installation

See [Installation Guide](docs/INSTALLATION.md).

## Usage

See [Command Reference](COMMANDS.md).

## Roadmap

See [Development Roadmap](docs/ROADMAP.md).

## Privacy

The current prototype processes camera frames locally. Training datasets and model files are stored locally and should not be uploaded publicly without reviewing them.

## License

MIT License.