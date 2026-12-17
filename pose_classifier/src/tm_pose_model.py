
import json
import numpy as np
import tensorflow as tf
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "pose_classifier" / "my-pose-model"

MODEL_JSON = MODEL_DIR / "model.json"
WEIGHTS_BIN = MODEL_DIR / "weights.bin"
METADATA_JSON = MODEL_DIR / "metadata.json"


def load_tm_pose_model():
    # Read model architecture and metadata
    with open(MODEL_JSON, "r", encoding="utf-8") as file:
        model_config = json.load(file)

    with open(METADATA_JSON, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    labels = metadata["labels"]

    # Recreate the exported Dense classifier
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(14739,)),
        tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(3, activation="softmax", use_bias=False)
    ])

    # Read weights in the exact manifest order
    manifest = model_config["weightsManifest"][0]["weights"]
    raw_weights = np.fromfile(WEIGHTS_BIN, dtype=np.float32)

    weights = []
    offset = 0

    for item in manifest:
        shape = item["shape"]
        count = int(np.prod(shape))

        array = raw_weights[offset:offset + count]

        if len(array) != count:
            raise ValueError(f"Weight size mismatch: {item['name']}")

        weights.append(array.reshape(shape))
        offset += count

    if offset != len(raw_weights):
        raise ValueError("Unused values found in weights.bin")

    model.set_weights(weights)

    return model, labels


if __name__ == "__main__":
    model, labels = load_tm_pose_model()

    print("Teachable Machine Pose classifier loaded!")
    print("Classes:", labels)
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    model.summary()
