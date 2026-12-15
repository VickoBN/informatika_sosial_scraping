import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "usernamekamu/sentimen-playstore-indobert"

@st.cache_resource
def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    return tok, model

tok, model = load_model()

st.title("Analisis Sentimen Ulasan Play Store")
st.write("Masukkan ulasan aplikasi, lalu klik tombol untuk melihat prediksinya.")

teks = st.text_area("Teks ulasan", height=150,
                    placeholder="Contoh: aplikasinya sering error, saldo terpotong tapi transaksi gagal")

if st.button("Prediksi"):
    if not teks.strip():
        st.warning("Teks tidak boleh kosong.")
    else:
        inputs = tok(teks, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
        idx = int(probs.argmax())
        label = model.config.id2label[idx]

        if label == "Positif":
            st.success(f"Sentimen: **{label}**")
        else:
            st.error(f"Sentimen: **{label}**")
        st.metric("Tingkat keyakinan", f"{probs[idx]*100:.2f}%")
        st.progress(float(probs[idx]))
        st.caption(f"Negatif: {probs[0]*100:.1f}%, Positif: {probs[1]*100:.1f}%")
