import os
import sys
from pathlib import Path

os.environ["VIGIEHOME_DATABASE_URL"] = "sqlite://"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Sources"))

import numpy as np
import pandas as pd
import pytest

from ML import (
    SCENARIOS_BASELINE,
    appliquer_seuil,
    calculer_delai_detection,
    comparer_modeles,
    evaluer_modele,
    execute_Baseline,
    executer_modele_if,
    executer_modele_ocsvm,
    extraire_alertes_baseline,
    normaliser_scores,
    optimiser_seuil,
    preparer_features_ml,
    separer_train_test,
)


def creer_fenetres_synthetiques(nb_jours: int = 10) -> pd.DataFrame:
    """Construit un dataset fenêtré normal (sans anomalie) sur `nb_jours` jours."""
    timestamps = pd.date_range("2026-01-01 00:00", periods=48 * nb_jours, freq="30min")
    lignes = []
    for idx, ts in enumerate(timestamps):
        h = ts.hour
        if h in {8, 12, 18} and ts.minute == 0:
            piece = "Cuisine"
            activite = 3 + (idx % 2)
            nb_capteurs = 2
            inact = 0.0
        elif 8 <= h < 21:
            piece = ("Salon", "Chambre", "Salle_de_bain", "Couloir")[h % 4]
            activite = 2 + (idx % 3)
            nb_capteurs = 2
            inact = 0.0
        else:
            piece = "Inactif"
            activite = 0
            nb_capteurs = 0
            inact = 1800.0
        lignes.append(
            {
                "timestamp": ts,
                "niveau_activite": activite,
                "nb_capteurs_actifs": nb_capteurs,
                "piece_dominante": piece,
                "inactivite": inact,
                "duree_fenetre": 1800.0,
            }
        )
    return pd.DataFrame(lignes)


def test_separer_train_test_chronologique_sans_fuite():
    df = creer_fenetres_synthetiques(nb_jours=10)
    # Mélange volontaire en entrée pour vérifier que le tri chronologique est imposé
    df_melange = df.sample(frac=1.0, random_state=99).reset_index(drop=True)

    df_train, df_test = separer_train_test(df_melange, ratio_train=0.7, seed=42)

    assert len(df_train) == int(len(df) * 0.7)
    assert len(df_test) == len(df) - len(df_train)
    assert df_train["timestamp"].is_monotonic_increasing
    assert df_test["timestamp"].is_monotonic_increasing
    # Zéro chevauchement temporel / zéro fuite de données
    assert df_train["timestamp"].max() < df_test["timestamp"].min()
    # Aucune anomalie injectée dans df_train, les 5 scénarios sont présents dans df_test
    assert "anomalie_reelle" not in df_train.columns
    assert "anomalie_reelle" in df_test.columns
    assert set(df_test["type_anomalie_reelle"].dropna().unique()) == set(SCENARIOS_BASELINE)

    # Reproductibilité avec le même seed
    df_train_2, df_test_2 = separer_train_test(df_melange, ratio_train=0.7, seed=42)
    pd.testing.assert_frame_equal(df_train, df_train_2)
    pd.testing.assert_frame_equal(df_test, df_test_2)


def test_preparer_features_ml_extrait_features_et_aligne_colonnes():
    df = creer_fenetres_synthetiques(nb_jours=10)
    df_train, df_test = separer_train_test(df, ratio_train=0.7, seed=42)

    df_train_ml, df_test_ml, colonnes_features = preparer_features_ml(df_train, df_test)

    # Features temporelles attendues
    for col in ("heure", "jour_semaine", "heure_sin", "heure_cos"):
        assert col in colonnes_features
        assert col in df_train_ml.columns
        assert col in df_test_ml.columns

    # Bornes trigonométriques valides
    assert df_train_ml["heure_sin"].between(-1.0, 1.0).all()
    assert df_train_ml["heure_cos"].between(-1.0, 1.0).all()

    # Alignement strict même si Porte_Entree n'apparaît que dans df_test
    assert "Porte_Entree" not in set(df_train["piece_dominante"].unique())
    assert "Porte_Entree" in set(df_test["piece_dominante"].unique())
    assert list(df_train_ml[colonnes_features].columns) == list(
        df_test_ml[colonnes_features].columns
    )
    assert not df_train_ml[colonnes_features].isna().any().any()
    assert not df_test_ml[colonnes_features].isna().any().any()

    # Colonnes d'origine préservées intactes
    assert "timestamp" in df_test_ml.columns
    assert "anomalie_reelle" in df_test_ml.columns
    assert "piece_dominante" in df_test_ml.columns
    pd.testing.assert_series_equal(df_test["anomalie_reelle"], df_test_ml["anomalie_reelle"])


def test_normaliser_scores_dans_intervalle_0_1():
    scores_train = np.array([-2.0, 0.0, 2.0])
    scores_test = np.array([-5.0, -2.0, 0.0, 1.0, 2.0, 10.0])

    norm = normaliser_scores(scores_train, scores_test)

    assert norm.shape == scores_test.shape
    assert np.all(norm >= 0.0) and np.all(norm <= 1.0)
    assert np.allclose(norm, [0.0, 0.0, 0.5, 0.75, 1.0, 1.0])

    # Cas dégénéré où tous les scores train sont identiques
    norm_const = normaliser_scores([1.0, 1.0], [0.5, 1.0, 1.5])
    assert np.allclose(norm_const, [0.0, 0.0, 1.0])


def test_appliquer_seuil_et_optimiser_seuil():
    timestamps = pd.date_range("2026-01-01 08:00", periods=6, freq="30min")
    df_res = pd.DataFrame(
        {
            "timestamp": timestamps,
            "anomalie_reelle": [0, 0, 1, 1, 0, 1],
            "score_anomalie": [0.10, 0.45, 0.65, 0.85, 0.40, 0.70],
        }
    )

    df_05 = appliquer_seuil(df_res, seuil=0.50)
    assert df_05["prediction_ml"].tolist() == [0, 0, 1, 1, 0, 1]

    df_07 = appliquer_seuil(df_res, seuil=0.70)
    assert df_07["prediction_ml"].tolist() == [0, 0, 0, 1, 0, 1]

    opt = optimiser_seuil(df_res, seuils=[0.30, 0.50, 0.70, 0.90])
    assert len(opt["resultats"]) == 4
    assert opt["meilleur_seuil"] == 0.50
    assert opt["meilleures_metriques"]["f1"] == 1.0
    assert opt["meilleures_metriques"]["fp_per_day"] == 0.0


def test_executer_modeles_ml_scores_normalises_et_seuil_configurable():
    df = creer_fenetres_synthetiques(nb_jours=10)
    df_train, df_test = separer_train_test(df, ratio_train=0.7, seed=42)
    df_train_ml, df_test_ml, colonnes_features = preparer_features_ml(df_train, df_test)

    df_if_bas, _ = executer_modele_if(df_train_ml, df_test_ml, colonnes_features, seuil=0.30)
    df_if_haut, _ = executer_modele_if(df_train_ml, df_test_ml, colonnes_features, seuil=0.90)
    assert df_if_bas["score_anomalie"].between(0.0, 1.0).all()
    assert df_if_bas["prediction_ml"].sum() >= df_if_haut["prediction_ml"].sum()

    df_svm_bas, _ = executer_modele_ocsvm(
        df_train_ml, df_test_ml, colonnes_features, seuil=0.30
    )
    df_svm_haut, _ = executer_modele_ocsvm(
        df_train_ml, df_test_ml, colonnes_features, seuil=0.90
    )
    assert df_svm_bas["score_anomalie"].between(0.0, 1.0).all()
    assert df_svm_bas["prediction_ml"].sum() >= df_svm_haut["prediction_ml"].sum()


def test_calculer_delai_detection_et_evaluer_modele():
    timestamps = pd.date_range("2026-01-01 08:00", periods=10, freq="30min")
    # Épisode 1 (indices 1..3) : détecté à l'indice 2 -> délai = 30 min
    # Épisode 2 (indices 6..8) : détecté à l'indice 8 -> délai = 60 min
    # Moyenne attendue = 45.0 min
    df_eval = pd.DataFrame(
        {
            "timestamp": timestamps,
            "anomalie_reelle": [0, 1, 1, 1, 0, 0, 1, 1, 1, 0],
            "prediction_ml": [0, 0, 1, 1, 0, 0, 0, 0, 1, 0],
        }
    )

    delai = calculer_delai_detection(
        df_eval, colonne_verite_terrain="anomalie_reelle", colonne_pred="prediction_ml"
    )
    assert delai == pytest.approx(45.0)

    metriques = evaluer_modele(
        df_eval,
        colonne_verite_terrain="anomalie_reelle",
        colonne_pred="prediction_ml",
        nom_modele="Isolation Forest",
        verbose=False,
    )
    assert metriques["model"] == "Isolation Forest"
    assert metriques["detection_delay"] == "45.0 min"
    assert metriques["detection_delay_min"] == 45.0
    assert metriques["fp"] == 0
    assert set(metriques.keys()) == {
        "model",
        "precision",
        "recall",
        "f1",
        "fp",
        "fp_per_day",
        "detection_delay",
        "detection_delay_min",
    }

    # Cas normal : détection immédiate dès la première fenêtre de chaque épisode -> 0.0 min
    df_immediat = df_eval.copy()
    df_immediat["prediction_ml"] = df_immediat["anomalie_reelle"]
    assert (
        calculer_delai_detection(
            df_immediat,
            colonne_verite_terrain="anomalie_reelle",
            colonne_pred="prediction_ml",
        )
        == 0.0
    )

    # Cas où aucune anomalie n'est détectée -> délai = None et "N/A"
    df_aucune = df_eval.copy()
    df_aucune["prediction_ml"] = 0
    assert (
        calculer_delai_detection(
            df_aucune,
            colonne_verite_terrain="anomalie_reelle",
            colonne_pred="prediction_ml",
        )
        is None
    )
    metriques_aucune = evaluer_modele(
        df_aucune, colonne_pred="prediction_ml", nom_modele="Vide", verbose=False
    )
    assert metriques_aucune["detection_delay"] == "N/A"
    assert metriques_aucune["detection_delay_min"] is None

    # Cas sans aucun épisode réel -> None
    df_sans_episode = df_eval.copy()
    df_sans_episode["anomalie_reelle"] = 0
    assert (
        calculer_delai_detection(
            df_sans_episode,
            colonne_verite_terrain="anomalie_reelle",
            colonne_pred="prediction_ml",
        )
        is None
    )


def test_comparer_modeles_et_compatibilite_baseline():
    df = creer_fenetres_synthetiques(nb_jours=10)
    resultat = comparer_modeles(df, seuil=0.5, ratio_train=0.7, seed=42)

    assert resultat["seuil"] == 0.5
    assert len(resultat["metrics"]) == 3
    noms = [m["model"] for m in resultat["metrics"]]
    assert noms == ["Baseline", "Isolation Forest", "One-Class SVM"]

    for m in resultat["metrics"]:
        assert 0.0 <= m["precision"] <= 1.0
        assert 0.0 <= m["recall"] <= 1.0
        assert 0.0 <= m["f1"] <= 1.0
        assert m["fp"] >= 0
        assert m["fp_per_day"] >= 0.0
        assert isinstance(m["detection_delay"], str)

    # La Baseline doit conserver de très bonnes performances sur les 5 scénarios injectés
    metriques_baseline = resultat["metrics"][0]
    assert metriques_baseline["recall"] >= 0.95
    assert metriques_baseline["f1"] >= 0.90

    # Format compatible GET /model/scores-distribution
    for nom in noms:
        dist = resultat["scores_distribution"][nom]
        assert set(dist.keys()) == {"bins", "normal", "anormal"}
        assert len(dist["bins"]) == len(dist["normal"]) == len(dist["anormal"]) == 10
        assert sum(dist["anormal"]) > 0
        assert sum(dist["normal"]) > 0

    # Vérifie que execute_Baseline et extraire_alertes_baseline restent pleinement opérationnels
    _, df_test = separer_train_test(df, ratio_train=0.7, seed=42)
    df_base = execute_Baseline(df_test)
    alertes = extraire_alertes_baseline(df_base)
    assert len(alertes) >= 5
    assert {a["type_anomalie"] for a in alertes} == set(SCENARIOS_BASELINE)
