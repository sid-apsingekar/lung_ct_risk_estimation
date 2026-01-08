import tensorflow as tf
import numpy as np

def generate_gradcam(model, image_tensor, last_conv_layer_name=None):
    if last_conv_layer_name is None:
        # auto-detect last Conv2D
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.output[0]
        ]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_tensor)
        tape.watch(conv_outputs)

        # Handle both (batch,) and (batch,1)
        if len(predictions.shape) == 1:
            loss = predictions
        else:
            loss = predictions[:, 0]


    grads = tape.gradient(loss, conv_outputs)

    if grads is None:
        raise RuntimeError("Gradients are None — model output not connected")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    return heatmap.numpy()



