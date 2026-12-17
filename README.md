<!--
  MULTIMODAL AI SYSTEM
  Premium GitHub Project README
-->

<div align="center">

<!-- BANNER: Add the final custom banner image here later -->
<img src="https://capsule-render.vercel.app/api?type=rect&color=0:020617,45:0E7490,100:6D28D9&height=8" width="100%" />

# 🧠 MULTIMODAL AI SYSTEM

### SEE · HEAR · UNDERSTAND · PREDICT

**One Platform. Multiple AI Intelligence.**

An integrated Artificial Intelligence project bringing together Image Classification, Audio Classification and Human Pose Analysis.

<br/>

<img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
<img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" />
<img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />

<img src="https://img.shields.io/badge/Domain-Artificial%20Intelligence-06B6D4?style=flat-square" />
<img src="https://img.shields.io/badge/Focus-Multimodal%20AI-8B5CF6?style=flat-square" />
<img src="https://img.shields.io/badge/Project-Development-F59E0B?style=flat-square" />

<br/><br/>

**[Explore Modules](#-the-three-ai-modules) · [Architecture](#-system-architecture) · [Screenshots](#-project-showcase) · [Installation](#-installation--setup) · [Developer](#-about-the-developer)**

</div>

---

# 🌌 01. Project Overview

**MultiModal AI System** is a modular Artificial Intelligence application designed to work with different forms of input data through specialized AI components.

Instead of focusing on only one type of data, this project explores three different AI domains in one system:

- 🖼️ **Computer Vision** — Image-based fruit classification.
- 🎙️ **Audio Intelligence** — Recognition of sound categories.
- 🧍 **Human Pose Analysis** — Pose-related visual analysis using MediaPipe.

The project demonstrates how different machine learning and deep learning technologies can be organized into a unified application.

## 💡 Project Vision

To build a modular AI platform where different intelligent components can process different types of real-world input and demonstrate their predictions through an integrated workflow.

---

# 🧭 02. Explore the Project

<div align="center">

| Section | Explore |
|:---:|:---|
| 🎯 | [Objectives](#-project-objectives) |
| ✨ | [Key Features](#-key-features) |
| 🧠 | [AI Modules](#-the-three-ai-modules) |
| 🏗️ | [Architecture](#-system-architecture) |
| 📸 | [Showcase](#-project-showcase) |
| 🛠️ | [Technology Stack](#-technology-stack) |
| ⚙️ | [Installation](#-installation--setup) |
| ▶️ | [Run Application](#-running-the-project) |
| 📂 | [Structure](#-project-structure) |
| 🔮 | [Future Scope](#-future-enhancements) |

</div>

---

# 🎯 03. Project Objectives

The main objectives of this project are:

1. Develop an image classification module using a trained deep learning model.
2. Build an audio classification module using TensorFlow Lite.
3. Demonstrate human pose analysis using MediaPipe and OpenCV.
4. Organize individual AI modules into a modular project structure.
5. Develop an integrated application and an interactive dashboard.
6. Understand real-time input processing and model inference.
7. Explore practical applications of multimodal AI technologies.

---

# ✨ 04. Key Features

| Feature | Description |
|:---|:---|
| 🖼️ Image Recognition | Classifies fruit images into supported categories. |
| 🎙️ Sound Recognition | Recognizes supported audio categories. |
| 🧍 Pose Analysis | Demonstrates human pose-related analysis. |
| 🔗 Modular Design | Keeps AI components organized separately. |
| 📊 Prediction Logging | Stores image prediction records in CSV format. |
| 🖥️ Combined Application | Brings image and audio components into one local application. |
| 🌐 Interactive Dashboard | Provides a Streamlit-based interface. |

---

# 🧠 05. The Three AI Modules

## 🖼️ Module 01 — Image Classification

<img src="https://img.shields.io/badge/MODULE-01-0EA5E9?style=for-the-badge" />

**Objective:** Identify fruit categories from image input.

### Supported Classes

| Class | Description |
|:---|:---|
| 🍎 Apple | Apple image category |
| 🍌 Banana | Banana image category |
| 🍊 Orange | Orange image category |
| 🌄 No-Fruit Background | Background or no-fruit category |

### Technical Details

- Framework: TensorFlow / Keras
- Input Image Size: 224 × 224
- Model: `keras_model.h5`
- Labels: `labels.txt`
- Image preprocessing: Normalization to the model's expected input range.
- Prediction Logging: `outputs/image_predictions/fruit_freshness_log.csv`

### Model Files

```text
models/
└── image/
    ├── keras_model.h5
    └── labels.txt
```

---

## 🎙️ Module 02 — Audio Classification

<img src="https://img.shields.io/badge/MODULE-02-8B5CF6?style=for-the-badge" />

**Objective:** Classify audio input into supported sound categories.

### Supported Classes

| Class | Description |
|:---|:---|
| 🔇 Background Noise | General background sound |
| 👏 Clap | Clapping sound |
| 👆 Snap | Finger snapping sound |
| 📢 Whistle | Whistling sound |

### Technical Details

- Framework: TensorFlow Lite
- Audio Processing: Librosa
- Microphone Input: SoundDevice
- Input Shape: ` [1, 44032] `
- Model Format: `.tflite`

### Model Files

```text
models/
└── audio_model/
    └── converted_tflite/
        ├── soundclassifier_with_metadata.tflite
        └── labels.txt
```

---

## 🧍 Module 03 — Human Pose Analysis

<img src="https://img.shields.io/badge/MODULE-03-06B6D4?style=for-the-badge" />

**Objective:** Demonstrate human pose-related analysis using computer vision.

### Technologies

- MediaPipe
- OpenCV
- Python

### Pose Demonstration Categories

- 🧍 Attentive
- ✋ Hand Raised
- 🌀 Distracted
- 🚫 No Person Detected

**Implementation Note:** The current demonstration uses MediaPipe-based pose processing. The exported Teachable Machine PoseNet model assets are also included in the project, but the complete PoseNet inference pipeline is not yet integrated.

---

# 🏗️ 06. System Architecture

The system is divided into three specialized processing modules.

```mermaid
flowchart TB
    A["MULTIMODAL AI SYSTEM"] --> B["Image Module"]
    A --> C["Audio Module"]
    A --> D["Pose Module"]

    B --> E["Image Preprocessing"]
    E --> F["TensorFlow / Keras Model"]
    F --> G["Image Prediction"]

    C --> H["Audio Processing"]
    H --> I["TensorFlow Lite Model"]
    I --> J["Sound Prediction"]

    D --> K["MediaPipe / OpenCV"]
    K --> L["Pose Analysis"]

    G --> M["Application Layer"]
    J --> M
    L --> M

    M --> N["Combined Application / Dashboard"]
```

## 🔄 Processing Workflow

1. Receive image, audio or camera input.
2. Process the input according to its modality.
3. Pass processed data to the corresponding AI component.
4. Generate a prediction or pose-related output.
5. Display results through the application interface.
6. Save supported prediction records where implemented.

---

# 📸 07. Project Showcase

Real screenshots from the project are included below.

## 🎙️ Audio Classification

<p align="center">
  <img src="screenshots/audio_classifier_live.png" width="85%" alt="Audio Classifier Live Screenshot"/>
</p>

## 🧍 Pose Classification Demonstrations

<p align="center">
  <img src="screenshots/pose_classifier_live.png" width="85%" alt="Pose Classifier Live"/>
</p>

<table>
<tr>
<td width="33%" align="center">
<b>Attentive</b><br/>
<img src="screenshots/pose_attentive.png" width="100%" alt="Attentive Pose"/>
</td>
<td width="33%" align="center">
<b>Hand Raised</b><br/>
<img src="screenshots/pose_hand_raised.png" width="100%" alt="Hand Raised Pose"/>
</td>
<td width="33%" align="center">
<b>No Person</b><br/>
<img src="screenshots/pose_no_person_detected.png" width="100%" alt="No Person Detected"/>
</td>
</tr>
</table>

---

# 🛠️ 08. Technology Stack

<div align="center">

### Programming Language
<img src="https://skillicons.dev/icons?i=python" />

### AI / Machine Learning
<img src="https://skillicons.dev/icons?i=tensorflow,opencv" />

### Development Tools
<img src="https://skillicons.dev/icons?i=vscode,github" />

</div>

| Category | Technologies |
|:---|:---|
| Programming | Python |
| Deep Learning | TensorFlow, Keras, TensorFlow Lite |
| Computer Vision | OpenCV, MediaPipe |
| Audio Processing | Librosa, SoundDevice |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Dashboard | Streamlit |

---

# ⚙️ 09. Installation & Setup

## Prerequisites

- Python 3.11.8
- Visual Studio Code
- Webcam for camera-based demonstrations
- Microphone for live audio input

## Step 1 — Clone Repository

```bash
git clone https://github.com/dhorajiyamisri/MultiModal-AI-System.git
```

## Step 2 — Navigate to Project

```bash
cd MultiModal-AI-System
```

## Step 3 — Create Virtual Environment

```bash
python -m venv .venv
```

## Step 4 — Activate Environment

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

## Step 5 — Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

# ▶️ 10. Running the Project

### Project Configuration

```bash
python config.py
```

### Project Readiness Check

```bash
python main.py
```

### Combined AI Application

```bash
python combined_app/src/combined_app.py
```

### Streamlit Dashboard

```bash
streamlit run combined_app/dashboard/app.py
```

**Note:** `main.py` performs a project readiness check; it does not launch the complete application. Live device access depends on local permissions. Direct SoundDevice microphone capture may need adaptation for cloud deployment.

---

# 📂 11. Project Structure

```text
MultiModal-AI-System/
│
├── audio_classifier/
│
├── image_classifier/
│
├── pose_classifier/
│   ├── my-pose-model/
│   │   ├── model.json
│   │   ├── metadata.json
│   │   └── weights.bin
│   └── src/
│
├── combined_app/
│   ├── dashboard/
│   │   └── app.py
│   ├── src/
│   │   └── combined_app.py
│   └── CONCEPTS.md
│
├── models/
│   ├── image/
│   └── audio_model/
│       └── converted_tflite/
│
├── data/
├── docs/
├── outputs/
├── screenshots/
│
├── config.py
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

---

# 🔮 12. Future Enhancements

The project can be extended with the following improvements:

- Complete Teachable Machine PoseNet inference integration.
- Improved audio classification performance and evaluation.
- Additional image and audio categories.
- Detailed accuracy, precision, recall and F1-score reports.
- More advanced real-time multimodal integration.
- Browser-compatible audio input for cloud deployment.
- Improved dashboard experience and deployment support.

---

# ⚠️ 13. Current Implementation Notes

- Image and audio models are included in the repository.
- Pose analysis currently uses a MediaPipe-based demonstration.
- Full Teachable Machine PoseNet inference integration remains pending.
- Model performance metrics should be added after a formal evaluation.
- Cloud deployment may require changes to local microphone and webcam input handling.

---

# 👩‍💻 14. About the Developer

<div align="center">

### MISARI DHORAJIYA

**AI & ML with Data Science Learner**

Interested in Artificial Intelligence, Machine Learning, Deep Learning and practical AI applications.

<br/>

<a href="https://github.com/dhorajiyamisri">
<img src="https://img.shields.io/badge/GitHub-Visit%20Profile-181717?style=for-the-badge&logo=github"/>
</a>

</div>

---

<div align="center">

## 💙 SEE. HEAR. UNDERSTAND. PREDICT.

**Built with curiosity, learning and Artificial Intelligence.**

⭐ If you find this project interesting, consider giving it a star!

<a href="#-multimodal-ai-system">⬆ Back to Top</a>

</div>

<!-- END OF README -->
