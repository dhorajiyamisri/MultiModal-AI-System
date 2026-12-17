
import tensorflow as tf
import numpy as np
import sounddevice as sd
import time

# ==========================================
# LIVE AUDIO CLASSIFIER + CLAP COUNTER
# ==========================================

MODEL_PATH = "models/audio_model/converted_tflite/soundclassifier_with_metadata.tflite"

LABELS = [
    "Background Noise",
    "Clap",
    "Snap",
    "Whistle"
]

SAMPLE_RATE = 44100
SAMPLES = 44032
CONFIDENCE_THRESHOLD = 85

# Load TFLite model
print("Loading Audio Classifier Model...")

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]

print("Model loaded successfully!")
print("Input shape:", input_details["shape"])
print("\nStarting Live Audio Detection...")
print("Clap your hands to test.")
print("Press CTRL + C to stop.\n")

clap_count = 0
last_clap_time = 0

try:
    while True:

        # Record approximately one second
        audio = sd.rec(
            SAMPLES,
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )

        sd.wait()

        # Prepare audio input
        audio = audio.reshape(1, SAMPLES)

        # Model prediction
        interpreter.set_tensor(input_details["index"], audio)
        interpreter.invoke()

        scores = interpreter.get_tensor(
            output_details["index"]
        )[0]

        prediction = int(np.argmax(scores))
        confidence = float(scores[prediction]) * 100

        predicted_label = LABELS[prediction]

        # Clap counter with confidence threshold
        if (
            predicted_label == "Clap"
            and confidence >= CONFIDENCE_THRESHOLD
            and time.time() - last_clap_time >= 1.0
        ):
            clap_count += 1
            last_clap_time = time.time()

        # Live terminal display
        print(
            f"Prediction: {predicted_label:<18} "
            f"Confidence: {confidence:6.2f}% "
            f"| Total Claps: {clap_count}"
        )

except KeyboardInterrupt:
    print("\n\nAudio Detection Stopped.")
    print("Final Clap Count:", clap_count)
