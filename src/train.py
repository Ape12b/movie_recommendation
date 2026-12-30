"""A transparent non-personalized baseline fitted only on the training split."""
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean


@dataclass(frozen=True)
class MovieMean:
    global_mean: float
    item_means: dict

    def predict(self, movie_id):
        return self.item_means.get(movie_id, self.global_mean)


def fit_movie_mean(ratings):
    if not ratings:
        raise ValueError("Training ratings cannot be empty")
    groups = defaultdict(list)
    for rating in ratings:
        groups[rating.movie_id].append(rating.score)
    return MovieMean(fmean(r.score for r in ratings),
                     {movie_id: fmean(scores) for movie_id, scores in groups.items()})
