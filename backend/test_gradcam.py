import tensorflow as tf
import numpy as np
import matplotlib .pyplot as plt
from PIL import Image

from utils.image_utils import preprocess_image
from utils.gradcam_utils import generate_gradcam

model = tf.keras.models.load_model("model/cnn_model_v4_xai.keras")

image_path = "test10.jpg"
image = Image.open(image_path).convert("L")

input_tensor = preprocess_image(image)
heatmap = generate_gradcam(model, input_tensor)

print("Heatmap stats : ")
print("Min : ",heatmap.min())
print("Max : ",heatmap.max())

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.title("Original CT slice")
plt.imshow(image,cmap="gray")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title("Grad-CAM Heatmap")
plt.imshow(image, cmap="gray")
plt.imshow(heatmap, cmap="jet", alpha=0.5)
plt.axis("off")

plt.savefig("gradcam_result_test10.png", bbox_inches="tight")
print("Grad-CAM saved as gradcam_result.png")