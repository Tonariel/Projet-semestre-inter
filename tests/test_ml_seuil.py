import os
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["VIGIEHOME_DATABASE_URL"] = "sqlite://"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Sources"))

from ML import evaluer_seuils, executer_modele_if


class TestSeuilModele(unittest.TestCase):
	def setUp(self):
		rng = np.random.default_rng(42)
		self.df_train = pd.DataFrame({
			"feature_a": rng.normal(0, 1, 80),
			"feature_b": rng.normal(0, 1, 80),
		})
		self.df_test = pd.DataFrame({
			"feature_a": [0.0, 0.2, 8.0, 10.0],
			"feature_b": [0.0, -0.1, 8.0, 10.0],
			"timestamp": pd.date_range("2026-01-01", periods=4, freq="12h"),
			"anomalie_reelle": [0, 0, 1, 1],
		})

	def test_scores_normalises_et_seuil_configurable(self):
		resultats_bas, _ = executer_modele_if(
			self.df_train, self.df_test, ["feature_a", "feature_b"], seuil=0.30
		)
		resultats_haut, _ = executer_modele_if(
			self.df_train, self.df_test, ["feature_a", "feature_b"], seuil=0.90
		)

		self.assertTrue(resultats_bas["score_anomalie"].between(0, 1).all())
		self.assertTrue(
			(resultats_haut["prediction_ml"] <= resultats_bas["prediction_ml"]).all()
		)

	def test_evaluer_seuils_retourne_f1_et_faux_positifs_par_jour(self):
		resultats = pd.DataFrame({
			"timestamp": pd.date_range("2026-01-01", periods=4, freq="12h"),
			"score_anomalie": [0.1, 0.4, 0.7, 0.95],
			"anomalie_reelle": [0, 0, 1, 1],
		})

		rapport = evaluer_seuils(resultats, seuils=[0.30, 0.90])

		self.assertEqual([ligne["seuil"] for ligne in rapport], [0.3, 0.9])
		self.assertIn("f1_score", rapport[0])
		self.assertIn("faux_positifs_par_jour", rapport[0])


if __name__ == "__main__":
	unittest.main()
