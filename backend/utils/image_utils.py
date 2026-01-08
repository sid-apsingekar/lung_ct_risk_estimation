import numpy as np
import tensorflow as tf

def preprocess_image_pil(image):
    
    img = np.array(image)

    if len(img.shape) == 3:
        img = tf.image.rgb_to_grayscale(img).numpy()

    if len(img.shape) == 2:
        img = np.expand_dims(img, axis=-1)

    img = tf.image.resize(img, (224, 224))

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    return img
