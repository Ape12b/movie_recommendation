import io
import unittest
from unittest.mock import patch

from src.data_preprocessing import Rating, chronological_split, read_ratings
from src.train import fit_movie_mean
from src.evaluate import evaluate, rmse


class BaselineTests(unittest.TestCase):
    def setUp(self):
        # Test ratings for movie 1 and a completely unseen movie 2.
        self.ratings = [Rating(1, 1, 1, 10), Rating(2, 1, 3, 20),
                        Rating(3, 1, 5, 30), Rating(1, 2, 4, 30)]

    def test_chronology_and_ties(self):
        train, test = chronological_split(list(reversed(self.ratings)), .25)
        self.assertEqual(len(train), 2)
        self.assertEqual(len(test), 2)
        self.assertLess(max(r.timestamp for r in train), min(r.timestamp for r in test))

    def test_unseen_movie_fallback_and_no_test_fit(self):
        train, _ = chronological_split(self.ratings, .25)
        model = fit_movie_mean(train)
        self.assertEqual(model.predict(1), 2)
        self.assertEqual(model.predict(2), 2)

    def test_metrics_include_cold_start(self):
        result = evaluate(self.ratings, .25)
        self.assertEqual(result["unseen_movie_ratings"], 1)
        self.assertEqual(result["unseen_user_ratings"], 1)
        self.assertAlmostEqual(result["movie_mean_rmse"], rmse([5, 4], [2, 2]))
        self.assertEqual(result["last_train_timestamp"], 20)
        self.assertEqual(result["first_test_timestamp"], 30)

    def test_csv_validation(self):
        with patch('builtins.open', return_value=io.StringIO('userId,movieId,rating,timestamp\n1,2,0.5,9\n')):
            self.assertEqual(read_ratings('ignored'), [Rating(1, 2, 0.5, 9)])
        with patch('builtins.open', return_value=io.StringIO('userId,movieId,rating,timestamp\n1,2,nan,9\n')):
            with self.assertRaises(ValueError):
                read_ratings('ignored')

    def test_invalid_split_refuses_to_leak(self):
        with self.assertRaises(ValueError):
            chronological_split([Rating(1, 1, 3, 0), Rating(2, 2, 4, 0)], .5)
        with self.assertRaises(ValueError):
            chronological_split(self.ratings, 1.0)


if __name__ == "__main__":
    unittest.main()
