
<!-- ================= PREMIUM HEADER ================= -->

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,50:0EA5E9,100:8B5CF6&height=250&section=header&text=MultiModal%20AI%20System&fontSize=45&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=See.%20Hear.%20Understand.%20Predict.&descAlignY=60&descSize=18" width="100%" />
</p>

<h1 align="center">🚀 MULTIMODAL AI SYSTEM</h1>

<h3 align="center">
  One Platform. Multiple AI Intelligence.
</h3>

<p align="center">
  An Advanced AI-Powered Platform Integrating Image Classification,
  Audio Classification and Human Pose Detection.
</p>

<!-- ================= BADGES ================= -->

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv">
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit">
  <img src="https://img.shields.io/badge/AI-MultiModal-purple">
  <img src="https://img.shields.io/badge/Status-In%20Development-yellow">
</p>

<p align="center">
  <b>🖼️ IMAGE AI &nbsp; | &nbsp; 🎙️ AUDIO AI &nbsp; | &nbsp; 🧍 POSE AI</b>
</p>

---

<!-- ================= NAVIGATION ================= -->

<h2 align="center">🧭 EXPLORE THE PROJECT</h2>

<p align="center">
  <a href="#-overview">🏠 Overview</a> &nbsp; • &nbsp;
  <a href="#-key-features">✨ Features</a> &nbsp; • &nbsp;
  <a href="#-ai-modules">🧠 AI Modules</a>
</p>

<p align="center">
  <a href="#-screenshots">📸 Screenshots</a> &nbsp; • &nbsp;
  <a href="#-architecture">🏗️ Architecture</a> &nbsp; • &nbsp;
  <a href="#-technology-stack">🛠️ Tech Stack</a>
</p>

<p align="center">
  <a href="#-installation">⚙️ Installation</a> &nbsp; • &nbsp;
  <a href="#-project-structure">📂 Structure</a> &nbsp; • &nbsp;
  <a href="#-author">👩‍💻 Author</a>
</p>

---

## 🌟 Overview

**MultiModal AI System** is an integrated Artificial Intelligence project designed to process and understand different forms of real-world input through multiple AI modules.

The platform brings together three major AI capabilities:

- 🖼️ **Image Classification** — Recognizes fruit categories from images.
- 🎙️ **Audio Classification** — Identifies sound categories from audio input.
- 🧍 **Human Pose Detection** — Detects human body landmarks and demonstrates pose-related recognition.

The project also includes a combined AI application and an interactive Streamlit dashboard to demonstrate multiple AI components in one organized environment.

### 💡 Project Vision

To explore how different AI models can work with different types of real-world data and bring their capabilities together in one intelligent platform.

### 🎯 Core Concept

<p align="center">
  <b>SEE 👁️ &nbsp; + &nbsp; HEAR 👂 &nbsp; + &nbsp; UNDERSTAND 🧠</b>
  <br><br>
  <b>ONE INTEGRATED MULTIMODAL AI SYSTEM 🚀</b>
</p>

---

<!-- NEXT: PART 2 - OBJECTIVES, FEATURES AND AI MODULES -->

<!-- ================= PROJECT OBJECTIVES ================= -->

## 🎯 Project Objectives

The primary objective of this project is to develop an integrated multi-modal AI platform capable of processing different types of real-world input through specialized AI modules.

### 🚀 What We Aim to Achieve

- 🖼️ Build an image classification system using deep learning.
- 🎙️ Develop an audio classification system for sound recognition.
- 🧍 Explore human pose detection and body landmark analysis.
- 🔗 Integrate multiple AI components into one application.
- 📊 Create an interactive dashboard for model demonstrations.
- ⚙️ Understand preprocessing, model inference and prediction workflows.
- 💡 Explore practical applications of Artificial Intelligence and Computer Vision.

---

<!-- ================= KEY FEATURES ================= -->

## ✨ Key Features

<table>
<tr>
<td width="50%">

### 🖼️ Image Intelligence
- Fruit image classification
- Four prediction categories
- Image preprocessing
- Prediction confidence output

</td>
<td width="50%">

### 🎙️ Audio Intelligence
- Live audio classification
- Sound recognition
- Four sound categories
- TensorFlow Lite inference

</td>
</tr>
<tr>
<td width="50%">

### 🧍 Pose Intelligence
- Human pose landmark detection
- Attentive pose demonstration
- Hand-raised pose demonstration
- No-person detection state

</td>
<td width="50%">

### 📊 Integrated Experience
- Combined AI application
- Streamlit dashboard
- Visual prediction results
- Modular project architecture

</td>
</tr>
</table>

---

<!-- ================= AI MODULES ================= -->

## 🧠 AI Modules — Deep Dive

This project is organized into three specialized AI modules, each designed to process a different type of input.

### 🖼️ 01. Image Classification Module

**Transforming images into intelligent predictions.**

The Image Classification module uses a trained TensorFlow/Keras model to identify fruit categories from image input.

**Supported Prediction Classes**

| Class | Description |
|---|---|
| 🍎 Apple | Identifies apple images |
| 🍌 Banana | Identifies banana images |
| 🍊 Orange | Identifies orange images |
| 🖼️ No-Fruit Background | Identifies images without a supported fruit |

**⚙️ Processing Pipeline**

1. Capture or upload an image.
2. Resize the image to `224 × 224`.
3. Normalize pixel values.
4. Pass the processed image to the trained model.
5. Generate class predictions.
6. Display the predicted result.
7. Save prediction information in the CSV log.

**🔬 Model Details**

| Parameter | Information |
|---|---|
| Framework | TensorFlow / Keras |
| Model Format | `.h5` |
| Input Dimensions | 224 × 224 |
| Model Location | `models/image/keras_model.h5` |
| Label File | `models/image/labels.txt` |

---

### 🎙️ 02. Audio Classification Module

**Turning sound signals into meaningful predictions.**

The Audio Classification module uses a TensorFlow Lite model to recognize different sound categories from audio input.

**Supported Sound Classes**

| Class | Description |
|---|---|
| 🔇 Background Noise | General background sound |
| 👏 Clap | Hand-clapping sound |
| 🤌 Snap | Finger-snapping sound |
| 🎵 Whistle | Whistling sound |

**⚙️ Processing Pipeline**

1. Capture audio input.
2. Prepare the audio signal.
3. Format the audio according to the model's expected input.
4. Run TensorFlow Lite inference.
5. Obtain prediction scores.
6. Display the predicted sound category.

**🔬 Model Details**

| Parameter | Information |
|---|---|
| Framework | TensorFlow Lite |
| Model Format | `.tflite` |
| Input Shape | `1 × 44032` |
| Model Location | `models/audio_model/converted_tflite/` |
| Label File | `labels.txt` |

---

### 🧍 03. Human Pose Detection Module

**Understanding human body positions through computer vision.**

The Pose module explores human body landmark detection and pose-related activity recognition.

**Demonstrated Pose Categories**

| Category | Description |
|---|---|
| 🧑‍💻 Attentive | Demonstrates an attentive posture |
| ✋ Hand Raised | Demonstrates a raised-hand posture |
| 🧍 Distracted | Pose-related distracted state |
| ⚠️ No Person Detected | No human detected in the camera view |

**⚙️ Processing Pipeline**

1. Capture webcam frames.
2. Process frames using computer vision.
3. Detect human body landmarks.
4. Analyze pose-related information.
5. Display the detection result.

**🔬 Technologies & Model Assets**

| Component | Information |
|---|---|
| Computer Vision | OpenCV |
| Landmark Detection | MediaPipe |
| Exported Model Assets | Teachable Machine Pose Model |
| Model Files | `model.json`, `metadata.json`, `weights.bin` |

**📌 Implementation Note**

The current pose demonstration uses MediaPipe-based landmark processing and pose-related logic. Teachable Machine PoseNet model assets are included in the repository, but their complete inference pipeline is not yet integrated into the combined application.

---

### 🔗 How the Three Modules Work Together

| AI Module | Input | Output |
|---|---|---|
| 🖼️ Image AI | Image / Webcam | Fruit category |
| 🎙️ Audio AI | Audio signal | Sound category |
| 🧍 Pose AI | Webcam frames | Pose-related detection |

**One platform. Three different input types. Multiple AI capabilities.** 🚀

---

<!-- NEXT: PART 3 - SCREENSHOTS, ARCHITECTURE AND TECHNOLOGY STACK -->

<!-- ================= SCREENSHOTS ================= -->

## 📸 Project Screenshots — Visual Showcase

Explore the visual demonstrations of the AI modules and their outputs.

### 🎙️ Audio Classification

<p align="center">
  <img src="screenshots/audio_classifier_live.png" width="85%" alt="Live Audio Classification">
</p>

<p align="center">
  <b>🎧 Live Audio Classification Interface</b><br>
  Sound recognition using a trained TensorFlow Lite model.
</p>

---

### 🧍 Human Pose Detection Gallery

<p align="center">
  <img src="screenshots/pose_classifier_live.png" width="85%" alt="Live Pose Classifier">
</p>

<p align="center">
  <b>🤖 Live Human Pose Detection</b><br>
  Demonstration of webcam-based human pose processing.
</p>

<table>
<tr>
<td width="50%" align="center">
  <img src="screenshots/pose_attentive.png" width="100%" alt="Attentive Pose">
  <b>🧑‍💻 Attentive Pose</b>
</td>
<td width="50%" align="center">
  <img src="screenshots/pose_hand_raised.png" width="100%" alt="Hand Raised Pose">
  <b>✋ Hand Raised</b>
</td>
</tr>
<tr>
<td colspan="2" align="center">
  <img src="screenshots/pose_no_person_detected.png" width="75%" alt="No Person Detected">
  <br>
  <b>⚠️ No Person Detected</b>
</td>
</tr>
</table>

---

<!-- ================= ARCHITECTURE ================= -->

## 🏗️ System Architecture

The system follows a modular architecture where each AI module processes its respective input independently.

### 🔄 High-Level Architecture

```mermaid
flowchart TD
    A["🚀 MultiModal AI System"] --> B["🖼️ Image Input"]
    A --> C["🎙️ Audio Input"]
    A --> D["🧍 Webcam / Pose Input"]

    B --> E["Image Preprocessing"]
    C --> F["Audio Preprocessing"]
    D --> G["Pose Landmark Processing"]

    E --> H["Image Classification Model"]
    F --> I["Audio TFLite Model"]
    G --> J["MediaPipe Pose Processing"]

    H --> K["Prediction Results"]
    I --> K
    J --> K

    K --> L["Combined Application"]
    K --> M["Streamlit Dashboard"]
```

### ⚙️ Processing Workflow

| Stage | Process | Purpose |
|---|---|---|
| 01 | Input Collection | Receive image, audio or webcam input |
| 02 | Preprocessing | Prepare data for model processing |
| 03 | Model Inference | Generate predictions or landmarks |
| 04 | Result Processing | Interpret model output |
| 05 | Visualization | Display results to the user |
| 06 | Logging | Store supported prediction records |

### 🔗 Application Components

- **Image Classifier:** Processes image input and predicts fruit categories.
- **Audio Classifier:** Processes sound input and predicts sound classes.
- **Pose Classifier:** Detects human body landmarks and demonstrates pose-related states.
- **Combined Application:** Brings the individual modules into a single local application.
- **Streamlit Dashboard:** Provides an interactive interface for image and audio demonstrations.

---

<!-- ================= TECHNOLOGY STACK ================= -->

## 🛠️ Technology Stack

The project uses a combination of deep learning, computer vision, audio processing and application development technologies.

### 🐍 Programming Language

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white">
</p>

### 🧠 AI & Deep Learning

<p>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white">
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white">
  <img src="https://img.shields.io/badge/TensorFlow_Lite-4285F4?style=for-the-badge&logo=tensorflow&logoColor=white">
</p>

### 👁️ Computer Vision

<p>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white">
  <img src="https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge">
</p>

### 🎙️ Audio Processing

<p>
  <img src="https://img.shields.io/badge/Librosa-Audio_Processing-blueviolet?style=for-the-badge">
  <img src="https://img.shields.io/badge/SoundDevice-Audio_Input-0A9396?style=for-the-badge">
</p>

### 📊 Data & Visualization

<p>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white">
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white">
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white">
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white">
</p>

### 🌐 Application & Development

<p>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white">
  <img src="https://img.shields.io/badge/VS_Code-007ACC?style=for-the-badge&logo=visualstudiocode&logoColor=white">
  <img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white">
</p>

---

<!-- NEXT: PART 4 - INSTALLATION, EXECUTION, PROJECT STRUCTURE AND FUTURE SCOPE -->

<!-- ================= INSTALLATION ================= -->

## ⚙️ Installation & Setup Guide

Follow these steps to set up the MultiModal AI System on your local machine.

### 📋 Prerequisites

Before installation, make sure you have:

- 🐍 Python 3.11.8
- 💻 Visual Studio Code
- 🌐 Git (optional, for cloning)
- 📷 Webcam for live image and pose demonstrations
- 🎙️ Microphone for live audio classification

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/dhorajiyamisri/MultiModal-AI-System.git
```

### 2️⃣ Navigate to the Project

```bash
cd MultiModal-AI-System
```

### 3️⃣ Create a Virtual Environment

```bash
python -m venv .venv
```

### 4️⃣ Activate the Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5️⃣ Install Required Libraries

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## ▶️ Running the Application

The project provides different entry points for initialization, combined execution and dashboard interaction.

### 🧩 Project Initialization

```bash
python config.py
```

This checks the project configuration.

```bash
python main.py
```

This runs the main project readiness check.

### 🔗 Combined AI Application

```bash
python combined_app/src/combined_app.py
```

Launches the combined local application with its image, audio and pose-related components.

### 🌐 Streamlit Dashboard

```bash
streamlit run combined_app/dashboard/app.py
```

Opens the interactive dashboard in your browser.

**📌 Note:** Live webcam and microphone functionality depends on local device access and permissions. A cloud-hosted dashboard may require browser-based microphone input instead of direct `sounddevice` access.

---

<!-- ================= PROJECT STRUCTURE ================= -->

## 📂 Project Structure

The repository is organized into modular folders to keep models, implementation files, documentation and outputs separate.

```text
MultiModal-AI-System/
│
├── 📁 audio_classifier/
│   └── Audio classification module
│
├── 📁 image_classifier/
│   └── Image classification module
│
├── 📁 pose_classifier/
│   ├── 📁 my-pose-model/
│   │   ├── model.json
│   │   ├── metadata.json
│   │   └── weights.bin
│   └── 📁 src/
│
├── 📁 combined_app/
│   ├── 📁 dashboard/
│   │   └── app.py
│   ├── 📁 src/
│   │   └── combined_app.py
│   └── CONCEPTS.md
│
├── 📁 models/
│   ├── 📁 image/
│   │   ├── keras_model.h5
│   │   └── labels.txt
│   └── 📁 audio_model/
│       └── 📁 converted_tflite/
│           ├── soundclassifier_with_metadata.tflite
│           └── labels.txt
│
├── 📁 data/
├── 📁 docs/
├── 📁 outputs/
├── 📁 screenshots/
│
├── ⚙️ config.py
├── 🚀 main.py
├── 📦 requirements.txt
├── 📄 .env.example
├── 📄 .gitignore
├── 📄 LICENSE
└── 📘 README.md
```

---

## 📚 Additional Documentation

The repository also includes supporting documentation for understanding the project.

| Resource | Purpose |
|---|---|
| `combined_app/CONCEPTS.md` | Concepts and implementation explanations |
| `docs/architecture/` | Architecture documentation |
| `docs/concepts/` | Technical concepts |
| `docs/dataset_info/` | Dataset information |
| `docs/model_evaluation/` | Model evaluation documentation |
| `docs/references/` | References and resources |
| `docs/user_guide/` | User guide |

---

## 🔮 Future Scope

This project provides a foundation for further development in multi-modal Artificial Intelligence.

### 🚀 Planned Improvements

- 🧍 Integrate the complete Teachable Machine PoseNet inference pipeline.
- 📊 Add detailed model evaluation metrics and visual reports.
- 🎙️ Improve audio classification performance.
- 🖼️ Expand image classification to additional categories.
- 🔗 Enhance integration between all AI modules.
- 🌐 Improve cloud deployment and browser-based input support.
- ⚡ Explore more advanced real-time multi-modal processing.

---

## ⚠️ Current Implementation Notes

- Image and audio models are included with their label files.
- The combined application provides an integrated demonstration.
- The Streamlit dashboard currently provides image and audio interfaces.
- The pose module uses MediaPipe-based processing for its current demonstration.
- Full Teachable Machine PoseNet inference integration remains a future improvement.

---

<!-- ================= AUTHOR ================= -->

## 👩‍💻 About the Developer

<p align="center">
  <img src="https://img.shields.io/badge/Developed%20By-Misari%20Dhorajiya-0EA5E9?style=for-the-badge">
</p>

<h3 align="center">✨ Misari Dhorajiya</h3>

<p align="center">
  AI & ML with Data Science Learner<br>
  Passionate about Artificial Intelligence, Machine Learning and Deep Learning.
</p>

<p align="center">
  <a href="https://github.com/dhorajiyamisri">
    <img src="https://img.shields.io/badge/GitHub-Visit%20Profile-181717?style=for-the-badge&logo=github">
  </a>
</p>

---

<p align="center">
  <b>🚀 SEE. HEAR. UNDERSTAND. PREDICT.</b>
  <br><br>
  Built with ❤️, curiosity and Artificial Intelligence.
  <br>
  <b>Thank You for Exploring This Project! 💙</b>
</p>

<p align="center">
  <a href="#-multimodal-ai-system">⬆️ Back to Top</a>
</p>
