import os
import sys
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# -------------------- Page config --------------------
st.set_page_config(
    page_title="Books Recommender",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- Optional local package path --------------------
SRC = Path(__file__).parent / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    from books_recommender.logger.log import logging
    from books_recommender.config.configuration import AppConfiguration
    from books_recommender.pipeline.training_pipeline import TrainingPipeline
    from books_recommender.exception.exception_handler import AppException
except Exception:
    logging = None
    AppConfiguration = None
    TrainingPipeline = None
    class AppException(Exception): pass

ART = Path("artifacts")

# -------------------- Small helpers --------------------
def safe_load(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def normalize_final_rating(df: pd.DataFrame) -> pd.DataFrame:
    # title
    if "title" not in df.columns:
        if "Book-Title" in df.columns:
            df = df.rename(columns={"Book-Title": "title"})
    # author
    if "Book-Author" in df.columns and "author" not in df.columns:
        df = df.rename(columns={"Book-Author": "author"})
    elif "author" not in df.columns:
        df["author"] = ""
    # image
    if "image_url" not in df.columns:
        for c in ("Image-URL-M", "Image-URL-L", "Image-URL-S"):
            if c in df.columns:
                df = df.rename(columns={c: "image_url"})
                break
        if "image_url" not in df.columns:
            df["image_url"] = ""
    return df

def fetch_poster(suggestion_indices, book_pivot, final_rating):
    poster_urls = []
    titles = [book_pivot.index[i] for i in suggestion_indices.ravel()]
    for t in titles:
        hit = final_rating.index[final_rating["title"] == t].tolist()
        if hit:
            row = final_rating.iloc[hit[0]]
            poster_urls.append(row.get("image_url", "") or "")
        else:
            poster_urls.append("")
    return poster_urls

def recommend(book_name, model, book_pivot, final_rating, k=6):
    where = np.where(book_pivot.index == book_name)[0]
    if len(where) == 0:
        raise AppException(f"Book ‘{book_name}’ not found in pivot index.")
    book_id = where[0]
    distances, suggestion = model.kneighbors(book_pivot.iloc[book_id:book_id+1], n_neighbors=k)
    titles = [book_pivot.index[i] for i in suggestion.ravel()]
    posters = fetch_poster(suggestion, book_pivot, final_rating)
    # convert distances to similarity in [0,1]
    d = np.array(distances.ravel())
    sim = 1 - (d / d.max()) if d.max() > 0 else np.ones_like(d)
    return titles, posters, sim.tolist()

def try_train():
    if TrainingPipeline is None:
        st.warning("Training pipeline not wired in this build.")
        return
    with st.spinner("Training the recommender…"):
        obj = TrainingPipeline()
        obj.start_training_pipeline()
    st.success("Training completed!")
    if logging: logging.info("Training completed.")

# -------------------- Load artifacts --------------------
try:
    model = safe_load(ART / "model.pkl")                     # KNN model
    book_names = safe_load(ART / "book_names.pkl")           # iterable of titles
    final_rating = normalize_final_rating(safe_load(ART / "final_rating.pkl"))
    if (ART / "book_pivot.pkl").exists():
        book_pivot = safe_load(ART / "book_pivot.pkl")
    else:
        book_pivot = final_rating.set_index("title") if "title" in final_rating.columns else final_rating
except FileNotFoundError as e:
    st.error(f"Missing artifact: {e}")
    st.info("Ensure artifacts/model.pkl, book_names.pkl, final_rating.pkl (and optionally book_pivot.pkl) exist.")
    st.stop()

# -------------------- Custom CSS --------------------
st.markdown(
    """
    <style>
    .app-hero {
        background: radial-gradient(1000px 600px at top left, #e5f0ff 0%, rgba(0,0,0,0) 60%) no-repeat,
                    linear-gradient(135deg, #f7fbff 0%, #fff 60%);
        border: 1px solid rgba(0,0,0,0.06);
        padding: 28px 24px;
        border-radius: 16px;
        margin-bottom: 18px;
    }
    .muted { color: #65748b; }
    .book-card {
        border: 1px solid rgba(0,0,0,0.06);
        border-radius: 14px;
        padding: 12px;
        height: 100%;
        background: #fff;
        box-shadow: 0 2px 14px rgba(0,0,0,0.03);
    }
    .book-title { font-weight: 600; line-height: 1.2; }
    .book-author { color: #6b7280; font-size: 0.9rem; margin-top: 4px; }
    .progress-wrap {
        background: #f3f4f6;
        border-radius: 999px;
        height: 8px;
        overflow: hidden;
        margin-top: 10px;
    }
    .progress-bar {
        height: 100%;
        background: linear-gradient(90deg, #3b82f6, #22c55e);
    }
    .search-tip { font-size: 0.9rem; color: #6b7280; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- Sidebar --------------------
with st.sidebar:
    st.header("Controls")
    if st.button("🔧 Train Recommender"):
        try_train()

    rec_k = st.slider("Number of recommendations", min_value=3, max_value=10, value=5, step=1)
    show_similarity = st.checkbox("Show similarity bars", value=True)
    img_width = st.slider("Cover size (px)", min_value=110, max_value=220, value=150, step=10)

    st.write("---")
    st.caption("Dataset snapshot")
    st.metric("Books (unique)", f"{len(set(book_names)):,}")
    st.metric("Final rating rows", f"{len(final_rating):,}")
    if "author" in final_rating.columns:
        st.caption("Example authors:")
        example_authors = (
            final_rating["author"]
            .dropna()
            .astype(str)
            .str.strip()
            .replace("", np.nan)
            .dropna()
            .head(5)
            .tolist()
        )
        if example_authors:
            st.write(", ".join(example_authors))

# -------------------- Hero Header --------------------
st.markdown(
    """
    <div class="app-hero">
      <h1 style="margin:0;">📚 Book Recommender</h1>
      <div class="muted">KNN-based collaborative filtering over the user–item matrix. Type a title and get similar books instantly.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------- Search with live filter --------------------
# Convert to sorted list of unique strings
all_titles = sorted({str(t) for t in (book_names.tolist() if hasattr(book_names, "tolist") else list(book_names))})

colA, colB = st.columns([2, 3], gap="large")
with colA:
    query = st.text_input("Search title", value="", placeholder="Start typing a book name…")
filtered = [t for t in all_titles if query.lower() in t.lower()] if query else all_titles
with colB:
    choice = st.selectbox("Pick a book", options=filtered, index=0 if filtered else None, placeholder="Select a book…")

st.write("")

# -------------------- Recommend & Display --------------------
if st.button("🔍 Show Recommendations"):
    if not choice:
        st.warning("Please select a book first.")
        st.stop()

    with st.spinner("Finding similar books…"):
        try:
            titles, posters, sims = recommend(choice, model, book_pivot, final_rating, k=rec_k + 1)
        except Exception as e:
            st.error(str(e))
            st.stop()

    # usually first item is the query itself
    pairs = list(zip(titles, posters, sims))[1:rec_k+1]

    if not pairs:
        st.info("No recommendations found.")
    else:
        # 5 columns grid
        cols = st.columns(5, gap="large")
        for i, (t, p, s) in enumerate(pairs):
            with cols[i % 5]:
                st.markdown('<div class="book-card">', unsafe_allow_html=True)
                # Image
                if p:
                    st.image(p, use_container_width=False, width=int(img_width))
                else:
                    # Placeholder block if no cover
                    ph = np.full((int(img_width*1.4), int(img_width), 3), 240, dtype=np.uint8)
                    st.image(ph, caption="No cover", use_container_width=False)

                # Text
                st.markdown(f'<div class="book-title">{t}</div>', unsafe_allow_html=True)
                # lookup author if available
                author = ""
                hits = final_rating.index[final_rating["title"] == t].tolist()
                if hits:
                    a = final_rating.iloc[hits[0]].get("author", "")
                    author = a if isinstance(a, str) else ""
                if author:
                    st.markdown(f'<div class="book-author">{author}</div>', unsafe_allow_html=True)

                # Similarity bar
                if show_similarity:
                    pct = int(round(s * 100))
                    st.markdown(
                        f'''
                        <div class="progress-wrap">
                            <div class="progress-bar" style="width:{pct}%;"></div>
                        </div>
                        <div class="muted" style="font-size:0.85rem;margin-top:4px;">Similarity: {pct}%</div>
                        ''',
                        unsafe_allow_html=True
                    )
                st.markdown('</div>', unsafe_allow_html=True)

        st.toast("Recommendations ready!", icon="✅")
