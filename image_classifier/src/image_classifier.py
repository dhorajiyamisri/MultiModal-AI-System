
import cv2
import numpy as np
import tensorflow as tf
import csv
import time

from pathlib import Path
from datetime import datetime


# ==========================================
# 1. PROJECT PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "image" / "keras_model.h5"
LABELS_PATH = BASE_DIR / "models" / "image" / "labels.txt"

OUTPUT_DIR = BASE_DIR / "outputs" / "image_predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "fruit_freshness_log.csv"


# ==========================================
# 2. CREATE CSV FILE
# ==========================================

if not CSV_PATH.exists():

    with open(CSV_PATH, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Timestamp",
            "Predicted Fruit",
            "Confidence"
        ])


# ==========================================
# 3. KERAS COMPATIBILITY FIX
# ==========================================

class CompatibleDepthwiseConv2D(tf.keras.layers.DepthwiseConv2D):

    def __init__(self, *args, **kwargs):

        kwargs.pop("groups", None)

        super().__init__(*args, **kwargs)


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

print("Loading Image Classification Model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False,
    custom_objects={
        "DepthwiseConv2D": CompatibleDepthwiseConv2D
    }
)

with open(LABELS_PATH, "r") as file:

    class_names = [
        line.strip().split(" ", 1)[1]
        for line in file
    ]

print("Image model loaded successfully!")

print("Classes:", class_names)


# ==========================================
# 5. OPEN WEBCAM
# ==========================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    raise RuntimeError("Camera could not be opened!")

print("Webcam started successfully!")

print("Press S to save screenshot.")

print("Press Q to exit.")


# ==========================================
# 6. CSV LOGGER SETTINGS
# ==========================================

last_log_time = 0

LOG_INTERVAL = 5


# ==========================================
# 7. REAL-TIME IMAGE CLASSIFICATION
# ==========================================

try:

    while True:

        ret, frame = camera.read()

        if not ret:

            print("Unable to read camera frame.")

            break


        # Resize image

        image = cv2.resize(frame, (224, 224))


        # Convert BGR to RGB

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )


        # Normalize image

        image = (image / 127.5) - 1.0


        # Reshape image

        image = np.expand_dims(
            image,
            axis=0
        )


        # Model prediction

        prediction = model.predict(
            image,
            verbose=0
        )


        class_index = np.argmax(prediction[0])

        confidence = float(
            prediction[0][class_index]
        )

        predicted_class = class_names[class_index]


        # ======================================
        # 8. FRUIT FRESHNESS CSV LOGGER
        # ======================================

        current_time = time.time()

        if current_time - last_log_time >= LOG_INTERVAL:

            with open(CSV_PATH, "a", newline="") as file:

                writer = csv.writer(file)

                writer.writerow([

                    datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),

                    predicted_class,

                    round(confidence * 100, 2)

                ])

            last_log_time = current_time

            print(
                "Prediction logged:",
                predicted_class
            )


        # ======================================
        # 9. DISPLAY PREDICTION
        # ======================================

        cv2.putText(

            frame,

            f"Prediction: {predicted_class}",

            (20, 40),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.8,

            (0, 255, 0),

            2

        )


        # Display confidence

        cv2.putText(

            frame,

            f"Confidence: {confidence * 100:.2f}%",

            (20, 75),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (255, 255, 0),

            2

        )


        # ======================================
        # 10. CONFIDENCE BAR
        # ======================================

        bar_width = int(confidence * 250)

        cv2.rectangle(

            frame,

            (20, 100),

            (270, 125),

            (100, 100, 100),

            2

        )

        cv2.rectangle(

            frame,

            (20, 100),

            (20 + bar_width, 125),

            (0, 255, 0),

            -1

        )


        # ======================================
        # 11. DISPLAY WEBCAM
        # ======================================

        cv2.imshow(

            "Fruit Classification - Multi Modal AI",

            frame

        )


        # ======================================
        # 12. KEYBOARD CONTROLS
        # ======================================

        key = cv2.waitKey(1) & 0xFF


        # Save screenshot using S

        if key == ord("s"):

            screenshot_path = OUTPUT_DIR / "b1_image_result.jpg"

            cv2.imwrite(
                str(screenshot_path),
                frame
            )

            print(
                "Screenshot saved:",
                screenshot_path
            )


        # Exit using Q

        if key == ord("q"):

            print("Closing webcam...")

            break


finally:

    # ======================================
    # 13. RELEASE CAMERA
    # ======================================

    camera.release()

    cv2.destroyAllWindows()

    print("Image classification application closed.")
