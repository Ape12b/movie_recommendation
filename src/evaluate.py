"""CLI evaluation of global-mean and movie-mean rating predictors."""
import argparse
import json
import math
from statistics import fmean

from .data_preprocessing import chronological_split, read_ratings
from .train import fit_movie_mean


def rmse(actual, predicted):
    if len(actual) != len(predicted) or not actual:
        raise ValueError("RMSE requires matching nonempty vectors")
    return math.sqrt(fmean((a-p)**2 for a, p in zip(actual, predicted)))


def evaluate(ratings, test_fraction=0.2):
    train, test = chronological_split(ratings, test_fraction)
    model = fit_movie_mean(train)
    scores = [r.score for r in test]
    known_users = {r.user_id for r in train}
    cold_movies = sum(r.movie_id not in model.item_means for r in test)
    cold_users = sum(r.user_id not in known_users for r in test)
    return {
        "train_count": len(train),
        "test_count": len(test),
        "realized_test_fraction": len(test) / len(ratings),
        "last_train_timestamp": max(r.timestamp for r in train),
        "first_test_timestamp": min(r.timestamp for r in test),
        "unseen_movie_ratings": cold_movies,
        "unseen_user_ratings": cold_users,
        "global_mean_rmse": rmse(scores, [model.global_mean] * len(test)),
        "movie_mean_rmse": rmse(scores, [model.predict(r.movie_id) for r in test]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", default="data/raw/ratings.csv")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    args = parser.parse_args()
    results = evaluate(read_ratings(args.ratings), args.test_fraction)
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
