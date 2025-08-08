from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import numpy as np

# ✅ Load the trained model
model = load_model("garbage_system.h5")

# ✅ Define class names (in the same order as train_data.class_indices)
class_names = [
    "battery", "biological", "brown-glass", "cardboard", "clothes",
    "green-glass", "metal", "paper", "plastic", "shoes",
    "trash", "white-glass", "others"  # Add or adjust as per actual folders
]

# ✅ Function to predict a given image path
def predict_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)
    confidence = float(np.max(prediction))

    return {
        "predicted_class": class_names[predicted_index],
        "confidence": f"{confidence*100:.2f}%"
    }

# ✅ Test with a sample image
if __name__ == "__main__":
    test_path = "D:\waste_management\garbage_classification\biological\biological6.jpg"  # Replace with your image file
    result = predict_image(test_path)
    print("📦 Prediction:", result["predicted_class"])
    print("🔍 Confidence:", result["confidence"])
