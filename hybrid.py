def hybrid_recommend(content_recs, collab_recs, alpha=0.6):
    scores = {}

    for movie, score in content_recs:
        scores[movie] = (1 - alpha) * score

    for movie, score in collab_recs:
        scores[movie] = scores.get(movie, 0) + alpha * score

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
