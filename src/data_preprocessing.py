"""Load MovieLens ratings and create a strict chronological holdout."""
import csv
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Rating:
    user_id: int
    movie_id: int
    score: float
    timestamp: int


def read_ratings(path):
    """Reject malformed input rather than silently transforming invalid ratings."""
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"userId", "movieId", "rating", "timestamp"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required columns: {sorted(required - set(reader.fieldnames or []))}")
        result = []
        for line_number, row in enumerate(reader, 2):
            try:
                rating = Rating(int(row["userId"]), int(row["movieId"]),
                                float(row["rating"]), int(row["timestamp"]))
                if (rating.user_id <= 0 or rating.movie_id <= 0 or rating.timestamp < 0
                        or not math.isfinite(rating.score) or not 0.5 <= rating.score <= 5):
                    raise ValueError("Rating or identifier out of range")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid rating at CSV line {line_number}") from exc
            result.append(rating)
    return result


def chronological_split(ratings, test_fraction=0.2):
    """All training timestamps precede all test timestamps, including ties.

    Uses a global timestamp boundary (not a per-user random split). A cluster
    of identical timestamps may increase the realized test fraction.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be strictly between 0 and 1")
    ordered = sorted(ratings, key=lambda rating: rating.timestamp)
    if len(ordered) < 2:
        raise ValueError("At least two ratings are required")
    cut_index = min(len(ordered)-1, max(1, int(len(ordered) * (1-test_fraction))))
    boundary = ordered[cut_index].timestamp
    train = [r for r in ordered if r.timestamp < boundary]
    test = [r for r in ordered if r.timestamp >= boundary]
    if not train or not test:
        raise ValueError("Timestamp ties leave an empty split; choose another test fraction or dataset")
    return train, test
