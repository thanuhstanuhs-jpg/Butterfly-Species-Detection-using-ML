import streamlit as st

st.set_page_config(
    page_title="Butterfly Species Detection",
    page_icon="🦋",
    layout="wide"
)

st.title("🦋 Butterfly Species Detection")
st.subheader("Butterfly Species Identification Using Machine Learning")

st.write("""
Welcome to our Butterfly Species Detection System.

Upload a butterfly photograph to begin.
""")

st.header("Project Features")

st.write("""
- Butterfly species identification
- Two butterfly datasets
- Image upload
- Scientific species name prediction
- Prediction confidence
- Top 5 predictions
""")

uploaded_file = st.file_uploader(
    "Upload a butterfly image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    st.image(uploaded_file, caption="Uploaded Butterfly")
    st.info("Prediction will be available after connecting the trained machine learning models.")
