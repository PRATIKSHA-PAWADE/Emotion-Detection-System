import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="🎭 Emotion AI", layout="centered")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap');
    .main { 
        background: linear-gradient(-45deg, #ee7752, #e73c7e, #23a6d5, #23d5ab);
        background-size: 400% 400%; animation: gradientShift 15s ease infinite;
        font-family: 'Poppins', sans-serif;
    }
    @keyframes gradientShift { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }
    .neon-header { font-size: 4rem; text-align: center; margin: 2rem 0; font-weight: 800;
        background: linear-gradient(45deg, #ff0080, #ff8c00, #40e0d0, #ff1493, #00ff7f);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        animation: neonGlow 2s infinite alternate; }
    @keyframes neonGlow { from { filter: drop-shadow(0 0 20px #ff0080); } to { filter: drop-shadow(0 0 30px #40e0d0); } }
    .cyber-panel { background: rgba(0,0,0,0.85); border: 2px solid #00ff41; border-radius: 20px;
        padding: 2rem; margin: 2rem 0; box-shadow: 0 0 50px rgba(0,255,65,0.3); }
    .emotion-display { background: linear-gradient(135deg, #667eea, #764ba2, #f093fb);
        padding: 2rem; border-radius: 20px; text-align: center; margin: 1.5rem 0;
        box-shadow: 0 20px 40px rgba(0,0,0,0.3); }
    .emoji-bounce { font-size: 4rem; animation: bounce 2s infinite; margin: 1rem 0; }
    @keyframes bounce { 0%, 20%, 53%, 80%, 100% { transform: translate3d(0,0,0); } 40%, 43% { transform: translate3d(0, -30px, 0); } }
    .neon-text { color: #00ff41; font-size: 2.5rem; font-weight: 800; text-transform: uppercase;
        text-shadow: 0 0 10px #00ff41, 0 0 20px #00ff41; animation: textFlicker 2s infinite alternate; }
    @keyframes textFlicker { 0%, 100% { text-shadow: 0 0 10px #00ff41, 0 0 20px #00ff41; } 50% { text-shadow: none; } }
    .upload-zone { border: 3px dashed #00ff41; border-radius: 20px; padding: 2rem;
        background: rgba(0,255,65,0.1); text-align: center; color: #00ff41; font-weight: 600;
        animation: borderPulse 3s infinite; }
    @keyframes borderPulse { 0%, 100% { border-color: #00ff41; } 50% { border-color: #ff0080; } }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("emotion_detection_pretrained.h5")

model = load_model()
class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
emojis = {'angry': '😡', 'disgust': '🤮', 'fear': '😱', 'happy': '🤩', 'neutral': '😶', 'sad': '😭', 'surprise': '🤯'}

st.markdown('<h1 class="neon-header">🎭 EMOTION AI</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align:center; color:#00ff41; font-size:1.5rem; font-weight:600;">⚡ NEXT-GEN EMOTION DETECTION ⚡</p>', unsafe_allow_html=True)

st.markdown('<div class="cyber-panel">', unsafe_allow_html=True)
uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

if not uploaded_file:
    st.markdown('<div class="upload-zone"><div style="font-size: 3rem;">🚀</div><h2>DRAG & DROP YOUR IMAGE</h2><p>JPG, JPEG, PNG</p></div>', unsafe_allow_html=True)
else:
    image = Image.open(uploaded_file)
    st.image(image, caption="🔍 Analyzing...", use_column_width=True)
    
    if image.mode != "RGB": image = image.convert("RGB")
    img_array = np.expand_dims(np.array(image.resize((128, 128))) / 255.0, axis=0)
    
    with st.spinner('🤖 AI PROCESSING...'):
        prediction = model.predict(img_array, verbose=0)
        pred_label = class_names[np.argmax(prediction)]
        confidence = np.max(prediction) * 100
    
    st.markdown(f"""
    <div class="emotion-display">
        <div class="emoji-bounce">{emojis[pred_label]}</div>
        <div class="neon-text">{pred_label}</div>
        <div style="color: white; font-size: 1.5rem; font-weight: 600;">CONFIDENCE: {confidence:.1f}%</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.progress(int(confidence))
    
    df = pd.DataFrame({"Emotion": [e.upper() for e in class_names], "Probability": prediction[0]})
    fig = px.bar(df, x="Emotion", y="Probability", title="🎯 ANALYSIS", color="Probability", color_continuous_scale=["#0080ff", "#00ff41", "#ff0080"])
    fig.update_traces(text=[f"{p:.1%}" for p in prediction[0]], textposition="outside")
    fig.update_layout(height=400, yaxis_tickformat=".0%", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', 
                     font=dict(color="#00ff41", family="Poppins"), title_x=0.5)
    st.plotly_chart(fig, use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)