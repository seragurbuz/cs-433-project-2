"""Regression checks for offline scoring and incomplete local training runs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import score
from .archive import ARCHIVE, records
from .run import STUDY


class AblationArchiveTest(unittest.TestCase):
    def test_complete_archive_matches_all_published_tables(self):
        self.assertEqual(len(STUDY), 33)
        score.verify()

    def test_missing_predictions_are_rejected(self):
        with np.load(ARCHIVE, allow_pickle=False) as saved:
            data = dict(saved)
        del data["full__selected"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            list(records(data))

    def test_incomplete_training_preserves_existing_results(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = root / "runs" / "seed72" / "results" / "scores.csv"
            summary.parent.mkdir(parents=True)
            summary.write_bytes(b"previous results")
            with patch.object(score, "HERE", root), self.assertRaisesRegex(
                FileNotFoundError, "Incomplete ablation"
            ):
                score.score_local(72)
            self.assertEqual(summary.read_bytes(), b"previous results")
            self.assertEqual(list(summary.parent.iterdir()), [summary])
