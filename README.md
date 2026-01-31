# 🎬 Movie Recommendation System

An industry-grade **hybrid movie recommender system** using content-based and collaborative filtering, built with Python and deployed using Streamlit.

---

## 🚀 Features
- Content-Based Filtering using TF-IDF + Cosine Similarity
- Collaborative Filtering using SVD (Surprise Library)
- Hybrid Recommendation Engine
- Cold-start handling using popularity-based recommendations
- Explainable recommendations
- Interactive Streamlit UI
- MovieLens 100K Dataset

---

## 🛠 Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Surprise
- Streamlit
- TMDB API (optional for posters)

---

## 📊 Evaluation Metrics
| Metric | Value |
|------|------|
| RMSE | < 1.0 |
| MAE | Low |
| Cosine Similarity | 0–1 |
| Coverage | High |

---

## 📂 Dataset
- MovieLens 100K
- 100,000 ratings
- 943 users × 1,682 movies

---

## ▶️ How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
