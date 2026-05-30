import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Plant Disease Intelligence System",
    page_icon="🌿",
    layout="centered"
)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/plant_disease_model.h5"
    )

model = load_model()

# ==========================================
# CLASS NAMES
# ==========================================

classes = [
    "Early Blight",
    "Healthy",
    "Late Blight"
]

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp{
background: linear-gradient(
135deg,
#134e5e,
#71b280
);
}

.main-title{
text-align:center;
font-size:45px;
font-weight:bold;
color:white;
margin-bottom:10px;
}

.sub-title{
text-align:center;
font-size:18px;
color:white;
margin-bottom:30px;
}

.result-card{
background:rgba(255,255,255,0.15);
backdrop-filter:blur(10px);
padding:25px;
border-radius:20px;
margin-top:20px;
text-align:center;
color:white;
border:1px solid rgba(255,255,255,0.3);
box-shadow:0px 8px 20px rgba(0,0,0,0.2);
}

.result-title{
font-size:24px;
font-weight:bold;
margin-bottom:10px;
}

.disease{
font-size:32px;
font-weight:bold;
color:#ffffff;
}

.confidence{
font-size:22px;
margin-top:10px;
}

.upload-box{
background:rgba(255,255,255,0.1);
padding:20px;
border-radius:15px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.markdown(
"""
<div class="main-title">
🌿 Plant Disease Intelligence System
</div>
""",
unsafe_allow_html=True
)

st.markdown(
"""
<div class="sub-title">
Upload a potato leaf image and detect plant diseases using CNN
</div>
""",
unsafe_allow_html=True
)

# ==========================================
# FILE UPLOADER
# ==========================================

uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "jpeg", "png"]
)

# ==========================================
# PREDICTION
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    img = image.resize(
        (128, 128)
    )

    img = np.array(img)

    if len(img.shape) == 2:
        img = np.stack(
            (img,) * 3,
            axis=-1
        )

    img = img / 255.0

    img = np.expand_dims(
        img,
        axis=0
    )

    prediction = model.predict(
        img,
        verbose=0
    )

    class_id = np.argmax(
        prediction
    )

    confidence = float(
        np.max(prediction) * 100
    )

    disease = classes[class_id]

    # ======================================
    # RESULT CARD
    # ======================================

    st.markdown(
    f"""
    <div class="result-card">

    <div class="result-title">
    🌱 Disease Detection Result
    </div>

    <div class="disease">
    {disease}
    </div>

    <div class="confidence">
    Confidence: {confidence:.2f}%
    </div>

    </div>
    """,
    unsafe_allow_html=True
    )

    # ======================================
    # CONFIDENCE BAR
    # ======================================

    st.write("### Prediction Confidence")

    st.progress(
        int(confidence)
    )

    st.metric(
        "Confidence Score",
        f"{confidence:.2f}%"
    )

    # ======================================
    # LOW CONFIDENCE WARNING
    # ======================================

    if confidence < 75:

        st.warning(
            """
            Low confidence prediction.

            Please upload a clear potato leaf image.
            """
        )

    # ======================================
    # RECOMMENDATIONS
    # ======================================

    st.write("## Treatment Recommendation")

    if disease == "Early Blight":

        st.warning(
            """
            ### Early Blight Detected

            Recommended Actions:

            • Remove infected leaves

            • Improve air circulation

            • Avoid excessive watering

            • Apply recommended fungicides

            • Monitor nearby plants
            """
        )

    elif disease == "Late Blight":

        st.error(
            """
            ### Late Blight Detected

            Recommended Actions:

            • Use copper-based fungicides

            • Isolate infected plants

            • Remove affected foliage immediately

            • Avoid water accumulation

            • Inspect neighboring plants
            """
        )

    else:

        st.success(
            """
            ### Healthy Plant

            Status:

            • No disease detected

            • Continue normal care

            • Maintain proper watering

            • Ensure adequate sunlight

            • Periodically inspect leaves
            """
        )

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown(
"""
<center>
Developed using CNN + Streamlit
</center>
""",
unsafe_allow_html=True
)