# MovieLens recommendation experiments

A small collaborative-filtering learning project based on MovieLens. The original notebook, [movie_recommendation.ipynb](notebooks/movie_recommendation.ipynb), explores user-based cosine KNN (Surprise). It uses a random holdout and expects a local `ratings.csv`; its historical outputs are not treated as a reproducible benchmark. The data's documented ratings are 0.5–5 stars, whereas the notebook reader specifies 1–5.

## Reproducible rating-prediction baseline

This branch adds a transparent baseline to the previously empty `src/` modules. It deliberately fits simple global-mean and movie-mean predictors before attempting personalized models. The latter falls back to the global training mean for an unseen movie. A global chronological split holds out later ratings; identical timestamps stay together to avoid leaking boundary events.

From the repository root, Python 3.10+ is sufficient:

```bash
python -m unittest discover -s tests
python -m src.evaluate --ratings data/raw/ratings.csv --test-fraction 0.2
```

No network service or GPU is needed. The JSON report includes train/test counts, the actual time cutoff, RMSE for both baselines, and cold-start rating counts for unseen movies/users. The five unit tests use synthetic data. A fresh checkout of this branch was also smoke-tested on its included development dataset with the command above: 80,668 train ratings and 20,168 test ratings, global-mean RMSE 1.079 and movie-mean RMSE 1.046. The global split exposes severe cold-start prevalence (18,247 test ratings from users absent in training; 3,044 from unseen movies). This is an exploratory rating-prediction run on a development dataset, not a published benchmark, a personalization result, or production accuracy.

## Data and scope

The included `data/raw/` files are the MovieLens small development dataset. Read its [dataset terms and citation](data/raw/README.txt) before reuse. The dataset is subject to its own license, including the restriction on commercial use without permission, independently of the repository's code license.

Reference: F. Maxwell Harper and Joseph A. Konstan, *The MovieLens Datasets: History and Context*, 2015, [DOI](https://doi.org/10.1145/2827872).

This project predicts held-out ratings, not ranked top-N recommendations. Next: implement a collaborative baseline against the same strict split, then evaluate ranked results with suitable user histories, candidate sets and cold-start handling. Do not interpret the item means as personalized recommendations.
