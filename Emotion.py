import numpy as np
import streamlit as st
import pandas as pd
import cv2
import time
from tensorflow.keras.models import load_model
from collections import Counter
import base64

model = load_model('model.h5')

df = pd.read_csv('My_Music.csv')
df.columns = df.columns.str.strip()


emotion_raga_map = {
    'Happy': 'Raag Desh',
    'Sad': 'Raag Bhairavi',
    'Angry': 'Raag Todi',
    'Fear': 'Raag Darbari Kanada',
    'Surprise': 'Raag Hamsadhwani',
    'Neutral': 'Raag Yaman',
    'Disgust': 'Raag Bageshree'
}

label_map = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']


def set_background(image_file):
    with open(image_file, "rb") as img_file:
        base64_string = base64.b64encode(img_file.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{base64_string}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}
        .stButton>button {{
            background: #4b15d4;
            color: white;
            border-radius: 8px;
            font-size: 18px;
            padding: 10px;
            transition: 0.3s;
            display: block;
            margin: 0 auto;
        }}
        .stButton>button:hover {{
            background: yellow;
            color: black;
            transform: scale(1.05);
        }}
        h2 {{
            text-align: center;
            color: black;
            font-weight: bold;
        }}
        h5 {{
            text-align: center;
            color: grey;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_background("wall.jpg")


st.markdown("""
    <div style='display: flex; justify-content: center; width: 100%;'>
        <h2 style='margin: 0; padding: 20; font-size: 32px;'>
            🎭 Emotion-Based Music Recommendation 🎶
        </h2>
    </div>
    """, unsafe_allow_html=True)
st.markdown("<h5><b>Let the Music vibe match your soul's current state</b></h5>", unsafe_allow_html=True)


cv2.ocl.setUseOpenCL(False)
cap = cv2.VideoCapture(0)

col1, col2, col3 = st.columns([1, 2, 1])
detected_emotion = 'No emotions detected'

with col2:
    st.markdown("<h3 style='text-align: center; color: white;'>📷 Live Camera Feed</h3>", unsafe_allow_html=True)
    camera_placeholder = st.empty()

    if st.button('📷 SCAN EMOTION'):
        emotions_list = []
        start_time = time.time()
        face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

        if face_cascade.empty():
            st.error("Error loading Haarcascade XML file!")

        while time.time() - start_time < 5:
            ret, frame = cap.read()
            if not ret:
                st.error("Camera feed failed. Try restarting.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(50, 50))

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y + h, x:x + w]
                cropped_img = cv2.resize(roi_gray, (48, 48))

                cropped_img = cropped_img.astype("float32") / 255.0
                cropped_img = np.expand_dims(cropped_img, axis=-1)   
                cropped_img = np.expand_dims(cropped_img, axis=0)    


                prediction = model.predict(cropped_img)
                max_index = int(np.argmax(prediction))
                detected_emotion = label_map[max_index]
                emotions_list.append(detected_emotion)

                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                cv2.putText(frame, detected_emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

            camera_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

        emotions_counter = Counter(emotions_list)
        detected_emotion = emotions_counter.most_common(1)[0][0] if emotions_counter else 'No emotions detected'

cap.release()



if detected_emotion in emotion_raga_map:
    recommended_raga = emotion_raga_map[detected_emotion]

    st.markdown(f"<h4 style='text-align: center; color: grey;'>🎭 Detected Emotion: <b>{detected_emotion}</b></h4>", unsafe_allow_html=True)
    st.markdown(f"<h4 style='text-align: center; color: grey;'>🎵 Raga for <b>{recommended_raga}</b></h4>", unsafe_allow_html=True)


    raga_row = df[df['Raga Name'].str.strip() == recommended_raga]

    if not raga_row.empty:
        raga_url = raga_row.iloc[0]['Raga Link'].strip()
        instrumental_raw = raga_row.iloc[0]['Instrumental Link'].strip()

        # 🎵Raga
        st.markdown(
            f"""
            <form action="{raga_url}" method="get" target="_self">
                <button style="
                    background-color:#4b15d4;
                    color:white;
                    border:none;
                    border-radius:8px;
                    padding:12px 24px;
                    font-size:16px;
                    margin: 20px auto;
                    display: block;
                    cursor: pointer;
                    text-align: center;
                " onmouseover="this.style.background='yellow'; this.style.color='black'"
                  onmouseout="this.style.background='#4b15d4'; this.style.color='white'">
                    ▶️ Play {recommended_raga}
                </button>
            </form>
            """,
            unsafe_allow_html=True
        )

        # 🎧Instrumental
        if instrumental_raw:
            instrumental_links = [link.strip() for link in instrumental_raw.split('|') if link.strip()]
            st.markdown(f"<h4 style='text-align: center; color: grey;'>🎼 Instrumentals for <b>{detected_emotion}</b></h4>", unsafe_allow_html=True)

            for idx, link in enumerate(instrumental_links, start=1):
                st.markdown(
                    f"""
                    <div style='text-align: center; margin-bottom: 10px;'>
                        <a href="{link}" target="_self">
                            <button style='
                                padding: 8px 18px;
                                font-size: 16px;
                                background-color: #FF8C00;
                                color: white;
                                border: none;
                                border-radius: 5px;
                                margin: 5px;
                                cursor: pointer;
                            ' onmouseover="this.style.background='yellow'; this.style.color='black'"
                              onmouseout="this.style.background='#FF8C00'; this.style.color='white'">
                                🎵 Play Instrumental {idx}
                            </button>
                        </a>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
        else:
            st.info("No instrumental links available for this emotion.")
    else:
        st.warning("Raga info not found in CSV. Check the file format.")
else:
    st.markdown("<h4 style='text-align: center; color: grey;'>😕 No emotions detected, please try again.</h4>", unsafe_allow_html=True)
