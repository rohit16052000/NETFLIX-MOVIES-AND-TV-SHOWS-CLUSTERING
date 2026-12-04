# Netflix Movies & TV Shows: Clustering and Recommendation

Groups **8,807 Netflix titles** into clusters of similar content using text features, and uses those clusters to power a **content-based recommendation system**.

## Dataset
- `netflix_titles.csv`: 8,807 titles (6,131 movies, 2,676 TV shows) with type, title, director, cast, country, date added, release year, rating, duration, genres and description

## Approach

### 1. Exploratory Data Analysis
Content distribution across **type, genre, country and rating**, plus durations, release years and additions over time.
- About 70% movies / 30% TV shows. The TV share of new additions rose every year from 2018 to 2021 (chi-square test, p < 0.05).
- The US, India and UK produce the most titles. India is mostly movies, while South Korea and Japan lean towards TV.
- International content, dramas and comedies dominate. TV-MA and TV-14 are the most common ratings.

### 2. Feature engineering: TF-IDF
Separate TF-IDF blocks for **description**, **genres**, **cast + director** (full names as single tokens) and **country**, combined with weights: 19,196 features.

### 3. Dimensionality reduction: PCA
PCA to **100 components** (77% of variance), then L2-normalised. Clustering raw TF-IDF gives near-zero silhouette scores because of the curse of dimensionality; PCA fixes this.

### 4. Clustering
| Method | k | Silhouette score |
|---|---|---|
| **K-Means** | 18 | **0.345** |
| Hierarchical (Ward, agglomerative) | 18 | 0.308 |

- k chosen with the **elbow method** and **silhouette analysis** for k = 2 to 30 (the point where silhouette gains level off)
- **Dendrogram** for the hierarchical structure; the two methods agree strongly (Adjusted Rand Index 0.69)
- Each cluster profiled by top genres, countries and description words (for example crime TV, K-drama style romance, anime, stand-up comedy, documentaries, horror)

### 5. Cluster-based recommendation system
For a given title: find its K-Means cluster, then rank titles **within that cluster** by cosine similarity and return the top 10.

| Evaluation (500 random titles) | Result |
|---|---|
| Recommendations sharing a genre with the query | 100% (random baseline: 25%) |
| Overlap with full-catalogue top-10 | 91% |
| Share of catalogue searched per query | 6% |

Example: *Stranger Things* → *Chilling Adventures of Sabrina, The Haunting of Hill House, The OA, Manifest…*

## Tech Stack
Python, Pandas, NumPy, Scikit-learn (TF-IDF, PCA, K-Means, AgglomerativeClustering, silhouette score), SciPy (dendrogram, chi-square), Matplotlib, Seaborn

## Files
- `Netflix_Movies_TV_Shows_Clustering.ipynb`: full analysis
- `netflix_titles.csv`: dataset
