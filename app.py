import os
from pathlib import Path

import streamlit as st
import pandas as pd
import altair as alt

from youtube_client import extract_video_id, fetch_comments
from inference import load_classifier, predict_sentiment, get_device
from preprocess import build_norm_map, compile_phrase_regexes, preprocess_p1, PHRASE_NORM

APP_TITLE = "Analisis Sentimen Komentar YouTube"

MODELS_DIR = Path("models")

# Fixed path (tidak ditampilkan)
PUBLIC_LEXICON_PATH = "assets/colloquial-indonesian-lexicon.csv"
PRIVATE_LEXICON_PATH = "assets/kamus_normalisasi.csv"

st.set_page_config(page_title=APP_TITLE, layout="wide")

# --- CSS: rapikan layout + center metrics + loading center ---
st.markdown(
    """
    <style>
      .block-container { max-width: 1050px; padding-top: 2.0rem; }
      h1 { text-align: center; margin-bottom: 0.25rem; }
      .subtitle { text-align:center; font-size: 1.05rem; margin-bottom: 1.3rem; opacity: 0.85; }

      div.stButton > button[kind="primary"] {
        background: #00AB91;        /* warna tombol */
        border: 1px solid #00AB91;
      }

      /* Hover */
      div.stButton > button[kind="primary"]:hover {
        background: #00BFA2;
        border-color: #00BFA2;
        color: white;
      }

      

      .metric-row { display:flex; justify-content:center; gap:60px; margin-top: 14px; margin-bottom: 18px; }
      .metric-item { text-align:center; min-width: 160px; }
      .metric-label { font-size: 18px; opacity: 0.9; }
      .metric-value { font-size: 54px; font-weight: 650; line-height: 1.0; margin-top: 8px; }

      .center-loading {
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 12px;
        margin: 18px 0 8px 0;
        font-size: 18px;
        opacity: 0.9;
      }
      .spinner {
        width: 18px;
        height: 18px;
        border: 3px solid rgba(0,0,0,0.15);
        border-top-color: rgba(0,0,0,0.7);
        border-radius: 50%;
        animation: spin 0.9s linear infinite;
      }
      @keyframes spin { to { transform: rotate(360deg); } }
    </style>
    """,
    unsafe_allow_html=True
)

def list_available_models(models_dir: Path) -> dict:
    """
    Cari subfolder dalam /models yang berisi config.json dan model weights.
    Return dict: {display_name: path_str}
    """
    out = {}
    if not models_dir.exists():
        return out
    for p in sorted(models_dir.iterdir()):
        if not p.is_dir():
            continue
        cfg = p / "config.json"
        w1 = p / "model.safetensors"
        w2 = p / "pytorch_model.bin"
        if cfg.exists() and (w1.exists() or w2.exists()):
            out[p.name] = str(p.as_posix())
    return out

@st.cache_resource
def cached_load_model(model_path: str):
    return load_classifier(model_path)

@st.cache_data
def cached_build_norm_map(pub_path: str, priv_path: str):
    return build_norm_map(pub_path, priv_path)

@st.cache_data
def cached_phrase_rx():
    return compile_phrase_regexes(PHRASE_NORM)

def build_distribution_chart(counts: pd.Series):
    """
    Chart Altair: warna beda tiap label + label angka di atas bar.
    """
    label_map = {
        "negatif": "Negative",
        "netral": "Neutral",
        "positif": "Positive",
        "negative": "Negative",
        "neutral": "Neutral",
        "positive": "Positive",
    }

    dfc = counts.rename_axis("label").reset_index(name="jumlah")
    dfc["label_disp"] = dfc["label"].astype(str).str.lower().map(lambda x: label_map.get(x, x.title()))

    order = ["Negative", "Neutral", "Positive"]
    dfc["label_disp"] = pd.Categorical(dfc["label_disp"], categories=order, ordered=True)
    dfc = dfc.sort_values("label_disp")

    color_scale = alt.Scale(
        domain=order,
        range=["#E74C3C", "#F1C40F", "#2ECC71"]  # Negative, Neutral, Positive
    )

    base = alt.Chart(dfc).encode(
        x=alt.X(
            "label_disp:N",
            title="",
            sort=order,
            axis=alt.Axis(labelAngle=0, labelFontSize=14, tickSize=0)
        ),
        y=alt.Y("jumlah:Q", title="Jumlah Komentar"),
        color=alt.Color("label_disp:N", scale=color_scale, legend=None),
        tooltip=[alt.Tooltip("label_disp:N", title="Label"),
                 alt.Tooltip("jumlah:Q", title="Jumlah")]
    )

    bars = base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)

    labels = base.mark_text(
        dy=-10,
        fontSize=13,
        color="#111827"
    ).encode(text=alt.Text("jumlah:Q"))

    chart = (bars + labels).properties(
        width=760,
        height=360,
        title="Distribusi Sentimen"
    ).configure_title(
        fontSize=22,
        anchor="middle"
    ).configure_axis(
        titleFontSize=14,
        labelFontSize=14,
        grid=True
    ).configure_view(
        strokeWidth=0
    )

    st.altair_chart(chart, use_container_width=True)

def metric_center_row(neg: int, neu: int, pos: int):
    st.markdown(
        f"""
        <div class="metric-row">
          <div class="metric-item">
            <div class="metric-label">Negative</div>
            <div class="metric-value">{neg}</div>
          </div>
          <div class="metric-item">
            <div class="metric-label">Neutral</div>
            <div class="metric-value">{neu}</div>
          </div>
          <div class="metric-item">
            <div class="metric-label">Positive</div>
            <div class="metric-value">{pos}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )

def get_count_robust(counts: pd.Series, keys) -> int:
    """
    Ambil count dari counts untuk variasi label (indo/eng/case).
    """
    for k in keys:
        if k in counts.index:
            return int(counts[k])
        k2 = str(k).lower()
        for idx in counts.index.astype(str):
            if idx.lower() == k2:
                return int(counts[idx])
    return 0

def main():
    api_key = st.secrets.get("YOUTUBE_API_KEY", "")

    st.title(APP_TITLE)
    st.markdown('<div class="subtitle">Masukkan URL atau ID video YouTube</div>', unsafe_allow_html=True)

    # Sidebar: dropdown model + parameter
    st.sidebar.header("Pengaturan")

    model_options = list_available_models(MODELS_DIR)
    if not model_options:
        st.sidebar.error("Tidak ada model terdeteksi di folder 'models/'.")
        st.sidebar.info("Pastikan: models/<nama_model>/config.json + model.safetensors")
        st.stop()

    default_model_name = "lora_merged_best" if "lora_merged_best" in model_options else list(model_options.keys())[0]
    selected_model_name = st.sidebar.selectbox(
        "Pilih model",
        options=list(model_options.keys()),
        index=list(model_options.keys()).index(default_model_name)
    )
    model_path = model_options[selected_model_name]

    max_comments = st.sidebar.slider("Maks. jumlah komentar", 50, 3000, 1200, step=50)
    batch_size = st.sidebar.selectbox("Batch size prediksi", [8, 16, 32, 64], index=2)
    max_length = st.sidebar.selectbox("Max length token", [64, 128, 256], index=1)

    st.sidebar.divider()
    st.sidebar.caption(f"Device: **{get_device()}**")

    if not api_key:
        st.error("YouTube API Key belum diset. Isi di `.streamlit/secrets.toml` dengan key `YOUTUBE_API_KEY`.")
        st.stop()

    # Input + tombol di samping
    c1, c2 = st.columns([6, 1.4], vertical_alignment="bottom")
    with c1:
        url_or_id = st.text_input(
            label="URL/ID",
            value="",
            placeholder="Contoh: https://www.youtube.com/watch?v=xxxx atau ID video",
            label_visibility="collapsed"
        )
    with c2:
        run_btn = st.button("Analisis", type="primary", use_container_width=True)

    if not run_btn:
        st.info("Masukkan URL/ID video, lalu klik **Analisis**.")
        return

    video_id = extract_video_id(url_or_id)
    if not video_id:
        st.error("Tidak bisa mengekstrak video ID. Pastikan URL/ID valid.")
        return

    # kamus fixed (tidak ditampilkan)
    if not (os.path.exists(PUBLIC_LEXICON_PATH) and os.path.exists(PRIVATE_LEXICON_PATH)):
        st.error("File kamus normalisasi tidak ditemukan di folder assets/.")
        st.stop()

    phrase_rx = cached_phrase_rx()

    with st.spinner("Memuat kamus normalisasi..."):
        norm_map = cached_build_norm_map(PUBLIC_LEXICON_PATH, PRIVATE_LEXICON_PATH)

    with st.spinner("Mengambil komentar dari YouTube..."):
        raw_comments = fetch_comments(video_id, api_key, max_comments=max_comments)

    if not raw_comments:
        st.warning("Tidak ada komentar yang berhasil diambil.")
        return

    df = pd.DataFrame(raw_comments)

    with st.spinner("Pra-pemrosesan (cleaning + case folding + normalisasi)..."):
        df["comment_clean"] = df["comment_text"].apply(lambda x: preprocess_p1(x, norm_map, phrase_rx))
    df = df[df["comment_clean"].str.len() > 0].reset_index(drop=True)
    if df.empty:
        st.warning("Semua komentar kosong setelah pra-pemrosesan.")
        return

    with st.spinner(f"Memuat model: {selected_model_name} ..."):
        tokenizer, model = cached_load_model(model_path)

    # Loading center untuk prediksi
    loading = st.empty()
    loading.markdown(
        """
        <div class="center-loading">
          <div class="spinner"></div>
          <div><b>Memprediksi sentimen...</b></div>
        </div>
        """,
        unsafe_allow_html=True
    )

    labels, probs = predict_sentiment(
        df["comment_clean"].tolist(),
        tokenizer=tokenizer,
        model=model,
        batch_size=batch_size,
        max_length=max_length,
    )
    loading.empty()

    df["sentimen_pred"] = labels

    st.markdown("---")
    st.subheader("Hasil Analisis")

    counts = df["sentimen_pred"].value_counts()
    build_distribution_chart(counts)

    neg = get_count_robust(counts, ["negatif", "negative"])
    neu = get_count_robust(counts, ["netral", "neutral"])
    pos = get_count_robust(counts, ["positif", "positive"])

    # metrics center
    metric_center_row(neg, neu, pos)

    # ===== JARAK TAMBAHAN di sini =====
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)

    with st.expander("Lihat contoh hasil (30 baris)"):
        show_cols = ["comment_text", "comment_clean", "sentimen_pred"]

        # optional prob
        if probs and isinstance(probs[0], dict):
            for k in probs[0].keys():
                df[f"prob_{k}"] = [p.get(k, None) for p in probs]
            show_cols += [c for c in df.columns if c.startswith("prob_")]

        st.dataframe(df[show_cols].head(30), use_container_width=True)

        csv_bytes = df[show_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh hasil (CSV)",
            data=csv_bytes,
            file_name=f"hasil_sentimen_{video_id}.csv",
            mime="text/csv",
        )

if __name__ == "__main__":
    main()
