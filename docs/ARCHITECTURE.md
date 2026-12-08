# System Architecture

## 1. Input Layer
Captures live webcam frames using OpenCV.

## 2. Computer Vision Layer
Processes frames and detects hand landmarks using MediaPipe.

## 3. Feature Extraction
Converts 21 hand landmarks into numerical feature vectors.

## 4. Classification Layer
Uses a machine learning model to classify hand gestures.

## 5. NLP Layer
Processes recognized gesture labels and constructs meaningful sentences.

## 6. Sentence Builder
Combines recognized outputs into a sentence.

## 7. Speech Layer
Converts generated text into audio using text-to-speech.