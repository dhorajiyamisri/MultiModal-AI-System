
import cv2
import os
import time
import threading
import numpy as np
import sounddevice as sd
import tensorflow as tf

# ==============================
# 1. PROJECT PATHS
# ==============================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

IMAGE_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "image", "keras_model.h5"
)

IMAGE_LABELS_PATH = os.path.join(
    BASE_DIR, "models", "image", "labels.txt"
)

AUDIO_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "audio_model",
    "converted_tflite",
    "soundclassifier_with_metadata.tflite"
)

AUDIO_LABELS_PATH = os.path.join(
    BASE_DIR,
    "models",
    "audio_model",
    "converted_tflite",
    "labels.txt"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

VIDEO_PATH = os.path.join(OUTPUT_DIR, "b4_combined.mp4")

# ==============================
# 2. IMAGE MODEL
# ==============================

def load_labels(path):
    with open(path, "r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


print("Loading Image AI model...")

image_model = tf.keras.models.load_model(
    IMAGE_MODEL_PATH,
    compile=False
)

image_labels = load_labels(IMAGE_LABELS_PATH)

print("Image AI loaded:", image_labels)


def predict_image(frame):
    resized = cv2.resize(frame, (224, 224))
    image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    image = np.asarray(image, dtype=np.float32)
    image = (image / 127.5) - 1.0
    image = np.expand_dims(image, axis=0)

    predictions = image_model.predict(image, verbose=0)[0]

    index = int(np.argmax(predictions))
    confidence = float(predictions[index]) * 100

    return image_labels[index], confidence


# ==============================
# 3. AUDIO MODEL
# ==============================

print("Loading Audio AI model...")

audio_interpreter = tf.lite.Interpreter(
    model_path=AUDIO_MODEL_PATH
)

audio_interpreter.allocate_tensors()

audio_input = audio_interpreter.get_input_details()
audio_output = audio_interpreter.get_output_details()

audio_labels = load_labels(AUDIO_LABELS_PATH)

AUDIO_SAMPLE_RATE = 44100
AUDIO_SAMPLES = 44032

audio_result = {
    "label": "Waiting for audio...",
    "confidence": 0.0
}

audio_lock = threading.Lock()
stop_audio = threading.Event()


def audio_worker():
    while not stop_audio.is_set():

        try:
            recording = sd.rec(
                AUDIO_SAMPLES,
                samplerate=AUDIO_SAMPLE_RATE,
                channels=1,
                dtype="float32"
            )

            sd.wait()

            audio_data = recording.reshape(1, -1)

            audio_interpreter.set_tensor(
                audio_input[0]["index"],
                audio_data
            )

            audio_interpreter.invoke()

            predictions = audio_interpreter.get_tensor(
                audio_output[0]["index"]
            )[0]

            index = int(np.argmax(predictions))
            confidence = float(predictions[index]) * 100

            with audio_lock:
                audio_result["label"] = audio_labels[index]
                audio_result["confidence"] = confidence

        except Exception as error:
            with audio_lock:
                audio_result["label"] = "Audio Error"
                audio_result["confidence"] = 0.0

            print("Audio Error:", error)

        stop_audio.wait(1)


# ==============================
# 4. POSE MODEL STATUS
# ==============================

POSE_STATUS = "TM Pose inference pending"

# TM model classifier requires actual PoseNet feature extraction.
# We do not generate fake predictions.


# ==============================
# 5. DASHBOARD PANEL
# ==============================

def draw_panel(frame, title, value, y):

    cv2.rectangle(
        frame,
        (10, y),
        (430, y + 65),
        (30, 30, 30),
        -1
    )

    cv2.putText(
        frame,
        title,
        (25, y + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        value,
        (25, y + 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )


# ==============================
# 6. MAIN APPLICATION
# ==============================

def main():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Webcam could not be opened.")
        return

    width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        VIDEO_PATH,
        cv2.VideoWriter_fourcc(*"mp4v"),
        20,
        (width, height)
    )

    if not writer.isOpened():
        print("Error: Video writer could not be opened.")
        camera.release()
        return

    audio_thread = threading.Thread(
        target=audio_worker,
        daemon=True
    )

    audio_thread.start()

    print("Combined AI Application Started!")
    print("Press Q to exit.")

    last_image_time = 0
    image_label = "Detecting..."
    image_confidence = 0.0

    try:
        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to read webcam frame.")
                break

            current_time = time.time()

            # Image prediction approximately every frame
            if current_time - last_image_time >= 0.2:
                try:
                    image_label, image_confidence = predict_image(frame)
                except Exception as error:
                    image_label = "Prediction Error"
                    image_confidence = 0.0
                    print("Image Error:", error)

                last_image_time = current_time

            with audio_lock:
                current_audio_label = audio_result["label"]
                current_audio_confidence = audio_result["confidence"]

            # Dashboard panels
            draw_panel(
                frame,
                "IMAGE AI",
                f"{image_label} ({image_confidence:.1f}%)",
                10
            )

            draw_panel(
                frame,
                "AUDIO AI",
                f"{current_audio_label} ({current_audio_confidence:.1f}%)",
                85
            )

            draw_panel(
                frame,
                "POSE AI",
                POSE_STATUS,
                160
            )

            cv2.putText(
                frame,
                "Press Q to Quit",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            writer.write(frame)

            cv2.imshow("MultiModal AI - Combined Application", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        stop_audio.set()
        camera.release()
        writer.release()
        cv2.destroyAllWindows()

        audio_thread.join(timeout=3)

        print("Combined Application Closed.")
        print("Video saved at:", VIDEO_PATH)


if __name__ == "__main__":
    main()
