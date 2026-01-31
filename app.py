import streamlit as st
from utils import load_movies, load_ratings
from content_based import build_content_model, recommend_movies
from collaborative import train_svd

st.set_page_config(page_title="Movie Recommender", layout="wide")

st.title("🎬 Movie Recommendation System")

movies = load_movies()
ratings = load_ratings()

similarity = build_content_model(movies)
svd_model, rmse, mae = train_svd(ratings)

st.sidebar.header("Select a Movie")
movie_choice = st.sidebar.selectbox("Movie", movies['title'].values)

if st.button("Recommend"):
    st.subheader("📌 Content-Based Recommendations")
    content_recs = recommend_movies(movie_choice, movies, similarity)

    for movie, score in content_recs:
        st.write(f"🎥 **{movie}** — Similarity: `{round(score, 2)}`")
        st.caption("Recommended because you liked similar genres")

    st.markdown("---")
    st.subheader("📊 Model Performance")
    st.write(f"RMSE: **{round(rmse, 3)}**")
    st.write(f"MAE: **{round(mae, 3)}**")
