
# MultiModal AI System – Concepts

## 1. Teachable Machine

Teachable Machine is a web-based tool developed by Google that allows users to train machine learning models without writing complex code.

It supports:
- Image Classification
- Audio Classification
- Pose Classification

## 2. Transfer Learning

Transfer Learning is a technique in which a model trained on a large dataset is reused for a new task.

Benefits:
- Saves training time.
- Requires less training data.
- Improves learning efficiency.

## 3. Feature Extraction

Feature Extraction means identifying important patterns or characteristics from raw input data.

Examples:
- Image: Shapes, edges, colors and textures.
- Audio: Frequency and sound patterns.
- Pose: Body keypoints and joint positions.

## 4. Image Classification

The Image Classifier identifies objects from camera frames.

Our image model recognizes:
- Apple
- Banana
- Orange
- No-Fruit Background

The model uses a 224 × 224 input image.

## 5. Audio Classification

The Audio Classifier recognizes sound categories.

Our audio model recognizes:
- Background Noise
- Clap
- Snap
- Whistle

Audio classification runs in a separate background thread so that webcam processing can continue.

## 6. Pose Classification

Pose Classification identifies human body poses using body keypoints and a trained classifier.

Our Teachable Machine pose classifier contains:
- Attentive
- Distracted
- Hand Raised

The exported classifier requires PoseNet feature extraction before it can produce actual predictions. This integration is still pending.

## 7. Combined Application

The Combined Application brings multiple AI models into one application.

Main features:
- Live webcam input.
- Image classification.
- Background audio classification.
- Pose model status panel.
- Live dashboard display.
- Video recording.

## 8. Threading

Threading allows multiple tasks to execute concurrently.

In this project, audio recording and classification run in a separate thread while the main thread processes webcam frames.

## 9. Model Summary

The model summary displays:
- Model architecture.
- Input shape.
- Output shape.
- Number of trainable parameters.
- Total parameters.

It helps us understand the internal structure of a neural network.

## 10. Conclusion

This project demonstrates how image, audio and pose classification components can be organized into a multimodal AI application.

The combined system provides a foundation for real-time multimodal AI processing.


---

# 11. Model Architecture and Summary

## 11.1 Image Classification Model

- Framework: TensorFlow / Keras
- Architecture: Sequential
- Feature output: 1280
- Final output: 4 classes
- Total Parameters: 538,708
- Trainable Parameters: 524,628
- Non-trainable Parameters: 14,080
- Model Size: 2.06 MB

## 11.2 Audio Classification Model

- Framework: TensorFlow Lite
- Input Tensor: audio_preproc_input
- Input Shape: (1, 44032)
- Input Data Type: Float32
- Output Tensor: Identity
- Output Shape: (1, 4)
- Total Tensors: 80
- Classes: Background Noise, Clap, Snap, Whistle

## 11.3 Pose Classification Model

- Framework: TensorFlow / Keras
- Architecture: Sequential
- First Dense Layer: 14,739 → 100 neurons
- Activation: ReLU
- Dropout Rate: 0.5
- Final Dense Layer: 100 → 3 neurons
- Output Activation: Softmax
- Total Parameters: 1,474,300
- Trainable Parameters: 1,474,300
- Non-trainable Parameters: 0
- Model Size: 5.62 MB
- Classes: Attentive, Distracted, Hand Raised

**Important:** The Pose classifier architecture and exported weights are loaded successfully. Actual PoseNet feature extraction is not yet integrated into the combined application.

## 11.4 Model Comparison

| Model | Framework | Output Classes | Parameters |
|---|---|---:|---:|
| Image AI | TensorFlow/Keras | 4 | 538,708 |
| Audio AI | TensorFlow Lite | 4 | Not reported |
| Pose AI | TensorFlow/Keras | 3 | 1,474,300 |

## 11.5 Final Observation

All three model architectures have been loaded and inspected successfully.

The combined application currently supports live image classification and background audio classification. Pose classifier architecture is available, while full PoseNet inference integration remains pending.

