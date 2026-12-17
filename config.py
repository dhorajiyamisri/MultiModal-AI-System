
from pathlib import Path

# Project Root Directory
BASE_DIR = Path(__file__).resolve().parent

# Main Project Directories
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

# Image Classifier
IMAGE_SIZE = (224, 224)
IMAGE_CLASSES = 4

# Audio Classifier
AUDIO_SAMPLE_RATE = 16000
AUDIO_DURATION = 1
AUDIO_CLASSES = 4

# Pose Classifier
POSE_KEYPOINTS = 17
POSE_FEATURES = 34
POSE_CLASSES = 3

# Application Settings
APP_TITLE = "Multi-Modal AI System"
APP_VERSION = "1.0.0"

print("Project configuration loaded successfully!")
print("Project Path:", BASE_DIR)
