import numpy as np
import tensorflow as tf
import matplotlib.cm as cm
from PIL import Image

IMG_SIZE = (224, 224)

# Correct DenseNet121 last conv layer
LAST_CONV_LAYER = "conv5_block16_concat"


def make_gradcam_heatmap(img_array, model):
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(LAST_CONV_LAYER).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap) if np.max(heatmap) != 0 else 1

    return heatmap


# 🔥 THIS FUNCTION MUST EXIST
def generate_gradcam(image, model):
    image = image.convert("RGB").resize(IMG_SIZE)
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    heatmap = make_gradcam_heatmap(img_array, model)

    heatmap = tf.image.resize(
        heatmap[..., np.newaxis],
        IMG_SIZE
    ).numpy().squeeze()

    heatmap_colored = cm.get_cmap("jet")(heatmap)[..., :3]

    overlay = (0.6 * img_array[0]) + (0.4 * heatmap_colored)
    overlay = np.clip(overlay, 0, 1)

    return overlay, heatmap
def calculate_infection_severity(heatmap):
    # Normalize again (safety)
    heatmap = heatmap / (heatmap.max() + 1e-8)

    # Threshold for "active infection regions"
    threshold = 0.5
    infected_pixels = np.sum(heatmap > threshold)
    total_pixels = heatmap.size

    percentage = (infected_pixels / total_pixels) * 100

    # Severity classification
    if percentage < 30:
        severity = "Mild"
    elif percentage < 60:
        severity = "Moderate"
    else:
        severity = "Severe"

    return percentage, severity