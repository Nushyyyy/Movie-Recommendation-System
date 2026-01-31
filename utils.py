import pandas as pd

def load_movies():
    cols = [
        'movie_id','title','release_date','video_release_date',
        'IMDb_URL','unknown','Action','Adventure','Animation',
        'Children','Comedy','Crime','Documentary','Drama','Fantasy',
        'Film-Noir','Horror','Musical','Mystery','Romance','Sci-Fi',
        'Thriller','War','Western'
    ]

    movies = pd.read_csv('ml-100k/u.item', sep='|', encoding='latin-1', names=cols)
    genre_cols = cols[5:]
    movies['genres'] = movies[genre_cols].apply(
        lambda x: '|'.join(x.index[x == 1]), axis=1
    )
    return movies[['movie_id', 'title', 'genres']]

def load_ratings():
    ratings = pd.read_csv(
        'ml-100k/u.data', sep='\t',
        names=['user_id', 'movie_id', 'rating', 'timestamp']
    )
    return ratings
