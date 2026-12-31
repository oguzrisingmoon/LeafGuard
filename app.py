"""
LeafGuard - Canlı Streamlit Web Uygulaması (Kamera + Fotoğraf Yükleme)
Çalıştırmak için:
    streamlit run app.py
"""
import os
import joblib
import numpy as np
import cv2
import streamlit as st
from PIL import Image

from feature_extraction import preprocess_and_segment, extract_features

MODEL_PATH = os.path.join("models", "leafguard_model.joblib")

st.set_page_config(page_title="LeafGuard | Yaprak Hastalığı Tespiti", layout="wide")
st.title("LeafGuard: Yaprak Hastalığı Tespiti ve Sınıflandırma")
st.caption("YZM309 (Görüntü İşleme) & YZM303 (Makine Öğrenmesi) Ortak Projesi — Oğuz Doğanay")

if not os.path.exists(MODEL_PATH):
    st.error(
        "Henüz eğitilmiş model bulunamadı! Önce terminalde `python train_model.py` "
        "komutunu çalıştırarak modeli eğitin."
    )
    st.stop()

bundle = joblib.load(MODEL_PATH)
classes = bundle["classes"]
models = bundle["models"]
best_name = bundle["best_model_name"]

tab_upload, tab_cam = st.tabs(["Fotoğraf Yükle", "Kamera ile Tara"])
input_img = None

with tab_upload:
    uploaded = st.file_uploader("Bir yaprak fotoğrafı seçin (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        input_img = Image.open(uploaded).convert("RGB")

with tab_cam:
    st.info("Telefonunuzda veya elinizde bir yaprak görselini kameraya tutup fotoğraf çekin.")
    cam_photo = st.camera_input("Kameradan Yaprak Tara")
    if cam_photo is not None:
        input_img = Image.open(cam_photo).convert("RGB")

if input_img is not None:
    img_bgr = cv2.cvtColor(np.array(input_img), cv2.COLOR_RGB2BGR)
    resized_bgr, seg_bgr, mask, lesion_mask = preprocess_and_segment(img_bgr)
    feat = extract_features(img_bgr).reshape(1, -1)

    # Görselleştirme panelleri
    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB), caption="1. Girdi Görüntüsü", use_container_width=True)
    with col2:
        st.image(cv2.cvtColor(seg_bgr, cv2.COLOR_BGR2RGB), caption="2. GÖ: HSV Segmentasyon", use_container_width=True)
    with col3:
        overlay = resized_bgr.copy()
        overlay[lesion_mask > 0] = (38, 159, 224)  # lezyon vurgusu (BGR)
        st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="3. GÖ: Lezyon Alanları", use_container_width=True)

    st.divider()
    best_model = models[best_name]
    pred_idx = int(best_model.predict(feat)[0])
    pred_label = classes[pred_idx]
    st.subheader(f"Tahmin ({best_name}): **{pred_label}**")

    # Tüm modellerin tahminlerini yan yana göster
    m_cols = st.columns(len(models))
    for col, (m_name, model) in zip(m_cols, models.items()):
        p_idx = int(model.predict(feat)[0])
        conf_text = ""
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(feat)[0]
            conf_text = f"%{probs[p_idx]*100:.1f}"
        with col:
            st.metric(label=m_name, value=classes[p_idx], delta=conf_text if conf_text else None)
