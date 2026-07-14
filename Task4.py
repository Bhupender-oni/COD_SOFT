import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer


class MovieRecommender:
    """
    Hybrid Recommendation System:
    1. Content-Based: Uses movie genres and descriptions (TF-IDF + Cosine Similarity).
    2. Collaborative Filtering: Uses Surprise library (SVD).
    """

    def __init__(self):
        self.movies_df = None
        self.tfidf_matrix = None
        self.cosine_sim = None

        # Create a small dummy dataset if no file is found
        self._create_dummy_data()
        self._build_content_model()

    def _create_dummy_data(self):
        """Create a sample movie dataset for demonstration."""
        data = {
            'movieId': [1, 2, 3, 4, 5],
            'title': [
                'The Matrix',
                'The Godfather',
                'The Dark Knight',
                'Pulp Fiction',
                'Forrest Gump'
            ],
            'genres': [
                'Action Sci-Fi',
                'Crime Drama',
                'Action Crime Drama',
                'Crime Drama Thriller',
                'Comedy Drama Romance'
            ],
            'description': [
                'A computer programmer discovers a shocking reality.',
                'The aging patriarch of an organized crime dynasty.',
                'When the menace known as the Joker wreaks havoc.',
                'The lives of two mob hitmen, a boxer, and others.',
                'The presidencies of Kennedy and Johnson, the Vietnam War.'
            ]
        }
        self.movies_df = pd.DataFrame(data)
        print(f"✅ Loaded {len(self.movies_df)} movies (Dummy Dataset).")
        print("To use real data, download MovieLens dataset and replace this.")

    def _build_content_model(self):
        """Build TF-IDF matrix and cosine similarities based on genres + descriptions."""
        # Combine genres and descriptions for richer features
        self.movies_df['combined'] = self.movies_df['genres'] + " " + self.movies_df['description']

        tfidf = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = tfidf.fit_transform(self.movies_df['combined'])
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

    def get_content_recommendations(self, movie_title, top_n=3):
        """
        Recommend movies similar to a given movie using content-based filtering.
        """
        if movie_title not in self.movies_df['title'].values:
            return f"Movie '{movie_title}' not found in database."

        idx = self.movies_df[self.movies_df['title'] == movie_title].index[0]
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_n + 1]  # Skip the first (itself)

        movie_indices = [i[0] for i in sim_scores]
        results = self.movies_df.iloc[movie_indices][['title', 'genres']]

        return results

    # --- Collaborative Filtering with Surprise (Optional) ---
    def run_collaborative_filtering(self):
        """
        Run collaborative filtering using the Surprise library.
        Requires: pip install surprise
        """
        try:
            from surprise import Dataset, Reader, SVD
            from surprise.model_selection import train_test_split
            from surprise import accuracy

            print("\n--- Collaborative Filtering Example ---")
            print("Loading MovieLens 100k dataset...")
            data = Dataset.load_builtin('ml-100k')
            trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

            # Use SVD algorithm (Matrix Factorization)
            model = SVD(n_factors=50, n_epochs=20, random_state=42)
            model.fit(trainset)
            predictions = model.test(testset)

            rmse = accuracy.rmse(predictions)
            print(f"✅ Model trained. RMSE: {rmse:.4f}")
            print("💡 This model can predict ratings for any user-item pair.")
            print("Example: User 1 - Movie 1 rating prediction:", model.predict(1, 1))

        except ImportError:
            print("⚠️ Surprise library not installed. Run: pip install surprise")
        except Exception as e:
            print(f"⚠️ Collaborative filtering error: {e}")


# --- Main Execution ---
if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("🎬 Movie Recommendation System")
    print("=" * 50 + "\n")

    recommender = MovieRecommender()

    # Content-Based Recommendation
    movie = 'The Dark Knight'
    print(f"📌 Movies similar to '{movie}':")
    results = recommender.get_content_recommendations(movie)
    print(results.to_string(index=False))

    print("\n" + "-" * 40)
    recommender.run_collaborative_filtering()