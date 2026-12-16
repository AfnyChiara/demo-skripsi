import re, torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL = {
    "BERT": ("afnchi/bert-klasifikasi-diskriminasi", "bert-base-uncased"),
    "BART": ("afnchi/bart-klasifikasi-diskriminasi", "facebook/bart-base"),
}

def bersihkan(t):
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"<[^>]+>", " ", t).replace("&amp;", "&")
    t = re.sub(r"@\w+", " ", t).replace("#", "")
    return re.sub(r"\s+", " ", t).strip()

@st.cache_resource
def muat(nama):
    repo, tok_asli = MODEL[nama]
    tok = AutoTokenizer.from_pretrained(tok_asli)
    model = AutoModelForSequenceClassification.from_pretrained(repo).eval()
    return tok, model

def prediksi(nama, teks):
    tok, model = muat(nama)
    x = tok([teks], truncation=True, padding=True, max_length=128, return_tensors="pt")
    if nama == "BART":
        x.pop("token_type_ids", None)
    with torch.no_grad():
        return torch.softmax(model(**x).logits, dim=-1)[0, 1].item()

st.set_page_config(page_title="Klasifikasi Diskriminasi Gender", layout="wide")
st.title("Klasifikasi Diskriminasi Gender")
st.caption("Demo model BERT dan BART (Kondisi B: dilatih dengan EXIST + EDOS)")

with st.expander("Info model"):
    st.write("Macro-F1 pada data uji gabungan: **BERT 0,795** · **BART 0,807**")

contoh = [
    "",
    "Women are too emotional to be good leaders.",
    "You're a good driver for a woman.",
    "Congratulations to the women's team on winning the championship!",
]
pilih = st.selectbox("Pilih contoh (opsional)", contoh)
teks = st.text_area("Masukkan teks berbahasa Inggris", value=pilih, height=120)

if st.button("Klasifikasi", type="primary"):
    if not teks.strip():
        st.warning("Teks masih kosong.")
    else:
        bersih = bersihkan(teks)
        hasil = {}
        kolom = st.columns(2)
        for kol, nama in zip(kolom, MODEL):
            with st.spinner(f"Memuat {nama}..."):
                p = prediksi(nama, bersih)
            hasil[nama] = p >= 0.5
            with kol:
                st.subheader(nama)
                if hasil[nama]:
                    st.error("Mengandung diskriminasi")
                else:
                    st.success("Tidak mengandung diskriminasi")
                st.metric("Keyakinan", f"{max(p, 1 - p) * 100:.1f}%")
                st.write(f"Peluang diskriminasi: {p * 100:.1f}%")
                st.progress(p)
        if hasil["BERT"] == hasil["BART"]:
            st.info("Kedua model memberikan hasil yang sama.")
        else:
            st.warning("Kedua model memberikan hasil yang berbeda untuk teks ini.")
