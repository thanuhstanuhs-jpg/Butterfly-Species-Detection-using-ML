import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

st.set_page_config(
    page_title="Butterfly Species Detection",
    page_icon="🦋",
    layout="wide"
)

st.title("🦋 Butterfly Species Detection")
st.subheader("Butterfly Species Identification Using Machine Learning")

st.write(
    "Upload a butterfly photograph to identify its species."
)

MODEL_PATH = "butterfly_model.keras"
CLASS_PATH = "species_classes.npy"
IMG_SIZE = 160

@st.cache_resource
def load_butterfly_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    classes = np.load(CLASS_PATH, allow_pickle=True)
    return model, classes

try:
    model, classes = load_butterfly_model()
    st.success("Butterfly model loaded successfully!")

    uploaded_file = st.file_uploader(
        "Upload a butterfly image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Butterfly",
            width=350
        )

        resized_image = image.resize((IMG_SIZE, IMG_SIZE))
        image_array = np.array(resized_image, dtype=np.float32)

        image_array = np.expand_dims(image_array, axis=0)
        image_array = preprocess_input(image_array)

        predictions = model.predict(image_array, verbose=0)[0]

        top_indices = np.argsort(predictions)[::-1][:5]

        best_index = top_indices[0]
        best_species = str(classes[best_index])
        confidence = float(predictions[best_index]) * 100

        st.header("Prediction Result")
        st.success(f"Predicted Species: {best_species}")
        st.metric("Confidence", f"{confidence:.2f}%")

        st.subheader("Top 5 Predictions")

        for index in top_indices:
            species = str(classes[index])
            probability = float(predictions[index]) * 100

            st.write(f"**{species}** — {probability:.2f}%")
            st.progress(
                min(max(float(predictions[index]), 0.0), 1.0)
            )

except Exception as error:
    st.error("Unable to load or use the butterfly model.")
    st.exception(error)
