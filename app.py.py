import streamlit as st
import subprocess
import os
import pandas as pd

# 1. Konfigurasi Halaman (Minimalis & Bersih)
st.set_page_config(
    page_title="Vocal Quality Analyzer",
    page_icon="🎙️",
    layout="centered"
)

# 2. Custom CSS untuk UI
st.markdown("""
    <style>
    h1, h2, h3 {
        color: #0A192F; 
        font-family: 'Helvetica', sans-serif;
    }
    
    .stButton>button {
        background-color: #E2725B;
        color: white;
        border-radius: 6px;
        border: none;
        width: 100%;
        transition: 0.2s;
    }
    .stButton>button:hover {
        background-color: #C85E48;
        color: white;
        box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    }

    div[data-testid="metric-container"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 15px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    </style>
""", unsafe_allow_html=True)

# 3. Header Aplikasi
st.title("🎙️ Vocal Quality Analyzer")
st.markdown("**Alat uji analisis sinyal digital untuk evaluasi efek audio pada kualitas rekaman vokal.**")
st.markdown("Sistem ini akan memprediksi metrik *Overall Quality* (MOS) beserta dimensi degradasi lainnya untuk observasi variasi SNR dan THD.")
st.divider()

# 4. Area Upload
st.subheader("1. Unggah File Audio")
uploaded_file = st.file_uploader("Pilih file vokal (.wav) hasil eksperimenmu", type=["wav"])

if uploaded_file is not None:
    st.audio(uploaded_file, format='audio/wav')
    
    st.divider()
    st.subheader("2. Mulai Analisis")
    
    if st.button("Analisis Kualitas Vokal Sekarang"):
        with st.spinner("Model sedang mengevaluasi sinyal audio..."):
            
            temp_path = "temp_audio.wav"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Eksekusi NISQA
            command = f"python run_predict.py --mode predict_file --pretrained_model weights/nisqa.tar --deg {temp_path} --output_dir results/"
            subprocess.run(command, shell=True)
            
            # Membaca hasil
            try:
                hasil_csv = pd.read_csv("results/NISQA_results.csv")
                
                mos = round(hasil_csv['mos_pred'].iloc[0], 2)
                noisiness = round(hasil_csv['noi_pred'].iloc[0], 2)
                coloration = round(hasil_csv['col_pred'].iloc[0], 2)
                discontinuity = round(hasil_csv['dis_pred'].iloc[0], 2)
                
                st.success("Analisis berhasil diselesaikan!")
                
                st.markdown("### Hasil Metrik Prediksi")
                
                col_main, col_empty = st.columns([1, 1])
                with col_main:
                    st.metric(label="Overall Quality (MOS)", value=f"{mos} / 5.0")
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(label="Noisiness", value=noisiness)
                with col2:
                    st.metric(label="Coloration", value=coloration)
                with col3:
                    st.metric(label="Discontinuity", value=discontinuity)
                    
                st.info("💡 **Catatan:** Semakin tinggi skor mendekati 5.0, semakin baik kualitas dan semakin minim degradasi pada dimensi tersebut.")
                
            except Exception as e:
                st.error("Terjadi kesalahan. Pastikan file model weights/nisqa.tar tersedia.")
            
            # Pembersihan
            if os.path.exists(temp_path):
                os.remove(temp_path)