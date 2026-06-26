import streamlit as st
import subprocess
import sys
from pathlib import Path
from PIL import Image

st.set_page_config(
    page_title="Klasifikasi Penyakit Mata",
    page_icon="👁️",
    layout="centered"
)

st.title("👁️ Klasifikasi 4 Penyakit Mata dengan CNN")
st.write("Upload citra fundus mata untuk diprediksi oleh model CNN.")

checkpoint = Path("runs/eyecnn/best_model.pt")

if not checkpoint.exists():
    st.error("File model tidak ditemukan: runs/eyecnn/best_model.pt")
    st.stop()

st.subheader("Informasi Model CNN")

st.write("Model yang digunakan: CNN / eyecnn")
st.write("Checkpoint model terbaik:")
st.code("runs/eyecnn/best_model.pt")

with st.expander("Lihat Arsitektur CNN"):
    result_model = subprocess.run(
        [
            sys.executable,
            "-c",
            "from eye_cnn.models import build_model; model = build_model('eyecnn'); print(model)"
        ],
        capture_output=True,
        text=True
    )

    if result_model.returncode == 0:
        st.code(result_model.stdout)
    else:
        st.error("Arsitektur model belum bisa ditampilkan.")
        st.code(result_model.stderr)

uploaded_file = st.file_uploader(
    "Pilih gambar mata",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    upload_dir = Path("uploaded_images")
    upload_dir.mkdir(exist_ok=True)

    image_path = upload_dir / uploaded_file.name

    with open(image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    image = Image.open(image_path)
    st.image(image, caption="Gambar yang diupload", use_container_width=True)

    if st.button("Prediksi"):
        with st.spinner("Model sedang memproses gambar..."):
            result = subprocess.run(
                [
                    sys.executable,
                    "predict.py",
                    "--checkpoint",
                    str(checkpoint),
                    "--image",
                    str(image_path)
                ],
                capture_output=True,
                text=True
            )

        if result.returncode == 0:
            st.success("Prediksi berhasil")
            st.code(result.stdout)
        else:
            st.error("Terjadi error saat prediksi")
            st.code(result.stderr)