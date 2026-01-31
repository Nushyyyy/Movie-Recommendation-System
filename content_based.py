import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build_content_model(movies):
    movies['combined_features'] = movies['genres'].str.replace('|', ' ')
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['combined_features'])
    similarity = cosine_similarity(tfidf_matrix)
    return similarity

def recommend_movies(title, movies, similarity, top_n=10):
    idx = movies[movies['title'] == title].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

    recommendations = []
    for i, score in scores:
        recommendations.append((movies.iloc[i]['title'], score))

    return recommendations
