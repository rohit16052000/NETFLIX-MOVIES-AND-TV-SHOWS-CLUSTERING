# Netflix Movies & TV Shows Clustering

Clusters 7,787 Netflix titles based on text features and builds a content-based recommendation system using unsupervised learning.

## Problem Statement

With thousands of titles on Netflix, content discovery is a challenge. This project groups similar movies and TV shows using text-based clustering to enable personalized recommendations within each cluster.

## Dataset

- Source: Netflix Titles dataset (Flixable, as of 2019)
- Records: 7,787 titles (movies + TV shows)
- Features used for clustering: title, director, cast, country, genre (listed_in), description

## Approach

- EDA on content distribution by type, genre, country, rating, and release year
- Text preprocessing: punctuation removal, stopword removal
- TF-IDF Vectorization (max 20,000 features) on combined text attributes
- PCA for dimensionality reduction (95% variance retained)
- K-Means clustering with Elbow method and Silhouette score analysis (k=2 to 21)
- Hierarchical clustering with dendrogram for optimal cluster validation
- Cluster-based recommendation system returning 10 similar titles for any given show

## Results

- Optimal clusters identified using Silhouette score and Elbow visualizer
- Recommender system successfully suggests similar content within clusters

## Tech Stack

- Python, Pandas, NumPy, Scikit-learn, NLTK
- Matplotlib, Seaborn, Plotly
- TfidfVectorizer, KMeans, AgglomerativeClustering, PCA

## Files

- `Netflix_Movies_TV_Shows_Clustering.ipynb` — Full pipeline: EDA, text preprocessing, TF-IDF, clustering, and recommender system
- `netflix_titles.csv` — Dataset
