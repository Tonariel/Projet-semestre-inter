import os
import random
import sys
import unittest
from datetime import datetime
from pathlib import Path

os.environ["VIGIEHOME_DATABASE_URL"] = "sqlite://"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Sources"))

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from DB import Alerte, Base, Notification, PersonneSurveillee, Proche, Utilisateur
from ML import SCENARIOS_BASELINE, evaluer_modele, execute_Baseline
from traitement import (
    ERREURS_SIMULEES,
    construire_dataframe_fenetres,
    erreur,
    generer_anomalies_capteurs,
    injecter_anomalies_fenetres,
)


class FakeEmailSender:
    def __init__(self):
        self.sent = []

    def send(self, canal, destinataire, sujet, contenu):
        self.sent.append((canal, destinataire, sujet, contenu))


def construire_fenetres_normales(nb_jours: int = 2) -> pd.DataFrame:
    """Construit un dataset fenêtré normal (aucune anomalie) sur nb_jours."""
    timestamps = pd.date_range("2026-01-01 00:00", periods=48 * nb_jours, freq="30min")
    lignes = []
    for ts in timestamps:
        h = ts.hour
        if h in {8, 12, 18} and ts.minute == 0:
            piece, activite, inact = "Cuisine", 3, 0.0
        elif 8 <= h < 21:
            piece = "Salon" if h % 2 == 0 else "Chambre"
            activite, inact = 3, 0.0
        else:
            piece, activite, inact = "Inactif", 0, 1800.0
        lignes.append(
            {
                "timestamp": ts,
                "niveau_activite": activite,
                "nb_capteurs_actifs": 1 if activite else 0,
                "piece_dominante": piece,
                "inactivite": inact,
                "duree_fenetre": 1800.0,
            }
        )
    return pd.DataFrame(lignes)


class ErreurSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        cls.Session = sessionmaker(bind=cls.engine)

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()

    def setUp(self):
        Base.metadata.drop_all(self.engine)
        Base.metadata.create_all(self.engine)
        session = self.Session()
        utilisateur = Utilisateur(nom="Martin", prenom="Alice")
        session.add(utilisateur)
        session.flush()
        personne = PersonneSurveillee(utilisateur_id=utilisateur.id)
        session.add(personne)
        session.commit()
        self.personne_id = personne.id
        session.close()

    def test_erreur_cree_des_anomalies_simulees_aleatoires(self):
        debut = datetime(2026, 1, 1, 0, 0)
        fin = datetime(2026, 1, 1, 23, 59)
        session = self.Session()

        alertes = erreur(
            session,
            self.personne_id,
            nombre_erreurs=2,
            debut=debut,
            fin=fin,
            rng=random.Random(42),
        )

        self.assertEqual(len(alertes), 2)
        self.assertEqual(len({alerte.type_anomalie for alerte in alertes}), 2)
        self.assertTrue(
            all(
                alerte.type_anomalie in ERREURS_SIMULEES
                and debut <= alerte.debut <= fin
                and alerte.horodatage == alerte.debut
                and alerte.statut == "active"
                for alerte in alertes
            )
        )
        self.assertEqual(session.query(Alerte).count(), 2)
        session.close()

    def test_erreur_respecte_plages_horaires_scores_durees_et_dedoublonnage(self):
        debut = datetime(2026, 1, 1, 0, 0)
        fin = datetime(2026, 1, 1, 23, 59)
        session = self.Session()

        alertes = erreur(
            session,
            self.personne_id,
            types_anomalies=list(SCENARIOS_BASELINE),
            debut=debut,
            fin=fin,
            rng=random.Random(7),
        )

        self.assertEqual(len(alertes), 5)
        for alerte in alertes:
            details = ERREURS_SIMULEES[alerte.type_anomalie]
            h_min, h_max = details["heures_valides"]
            s_min, s_max = details["score_plage"]
            self.assertGreaterEqual(alerte.debut.hour, h_min, msg=alerte.type_anomalie)
            self.assertLess(alerte.debut.hour, h_max, msg=alerte.type_anomalie)
            self.assertGreaterEqual(alerte.score_anomalie, s_min)
            self.assertLessEqual(alerte.score_anomalie, s_max)
            self.assertNotEqual(alerte.duree_estimee, "N/A")
            self.assertIn("Alice Martin", alerte.message)

        # Un second appel avec dédoublonnage activé ne crée aucun doublon
        doublons = erreur(
            session,
            self.personne_id,
            nombre_erreurs=2,
            debut=debut,
            fin=fin,
            rng=random.Random(7),
        )
        self.assertEqual(doublons, [])
        self.assertEqual(session.query(Alerte).count(), 5)

        with self.assertRaises(ValueError):
            erreur(
                session,
                self.personne_id,
                types_anomalies=["sejour_inhabituel"],
            )
        session.close()

    def test_erreur_peut_notifier_les_proches(self):
        session = self.Session()
        proche_user = Utilisateur(nom="Martin", prenom="Paul")
        session.add(proche_user)
        session.flush()
        session.add(
            Proche(
                utilisateur_id=proche_user.id,
                personne_surveillee_id=self.personne_id,
                courriel="paul@example.test",
                numero="5550100",
                type_notification="courriel",
                priorite=1,
            )
        )
        session.commit()

        sender = FakeEmailSender()
        alertes = erreur(
            session,
            self.personne_id,
            types_anomalies=["sortie_inhabituelle"],
            notifier=True,
            sender=sender,
            rng=random.Random(1),
        )

        self.assertEqual(len(alertes), 1)
        self.assertEqual(len(sender.sent), 1)
        self.assertEqual(sender.sent[0][1], "paul@example.test")
        self.assertEqual(session.query(Notification).count(), 1)
        session.close()

    def test_injecter_anomalies_fenetres_est_detecte_par_baseline(self):
        df_normal = construire_fenetres_normales(nb_jours=2)
        df_injecte = injecter_anomalies_fenetres(
            df_normal,
            scenarios=list(SCENARIOS_BASELINE),
            rng=random.Random(42),
        )

        self.assertIn("anomalie_reelle", df_injecte.columns)
        self.assertIn("type_anomalie_reelle", df_injecte.columns)
        types_injectes = set(df_injecte["type_anomalie_reelle"].dropna().unique())
        self.assertEqual(types_injectes, set(SCENARIOS_BASELINE))

        df_eval = execute_Baseline(df_injecte)
        types_detectes = set(df_eval["type_anomalie_baseline"].dropna().unique())
        self.assertEqual(types_detectes, set(SCENARIOS_BASELINE))

        metriques = evaluer_modele(df_eval, verbose=False)
        self.assertGreaterEqual(metriques["recall"], 0.99)
        self.assertGreaterEqual(metriques["precision"], 0.90)
        self.assertGreaterEqual(metriques["f1"], 0.95)
        self.assertIsNotNone(metriques["detection_delay_min"])

    def test_construire_dataframe_fenetres_continuite_et_validation(self):
        df_brut = pd.DataFrame(
            [
                ("2026-01-01 08:05:00", "M018", "ON"),
                ("2026-01-01 08:07:00", "M018", "OFF"),
                ("2026-01-01 09:00:00", "T001", "21.5"),
                ("2026-01-01 10:05:00", "M021", "ON"),
                ("2026-01-01 10:08:00", "M021", "OFF"),
            ],
            columns=["timestamp", "capteur", "valeur"],
        )
        df_brut["timestamp"] = pd.to_datetime(df_brut["timestamp"])
        df_brut = df_brut.set_index("timestamp")

        df_fen = construire_dataframe_fenetres(df_brut, duree_frame=pd.Timedelta(minutes=30))
        self.assertEqual(len(df_fen), 5)  # 08:00, 08:30, 09:00, 09:30, 10:00
        self.assertEqual(df_fen.loc[0, "piece_dominante"], "Cuisine")
        self.assertEqual(df_fen.loc[1, "piece_dominante"], "Inactif")
        self.assertEqual(df_fen.loc[2, "piece_dominante"], "Inactif")
        self.assertGreater(df_fen.loc[2, "inactivite"], df_fen.loc[1, "inactivite"])
        self.assertEqual(df_fen.loc[4, "piece_dominante"], "Salon")
        self.assertEqual(df_fen.loc[4, "inactivite"], 0.0)

        with self.assertRaises(ValueError):
            construire_dataframe_fenetres(df_brut.reset_index())
        with self.assertRaises(ValueError):
            construire_dataframe_fenetres(df_brut, duree_frame=pd.Timedelta(0))

    def test_injecter_anomalies_fenetres_reproductible_avec_seed_fixe(self):
        df_normal = construire_fenetres_normales(nb_jours=2)
        df_run_1 = injecter_anomalies_fenetres(
            df_normal, scenarios=list(SCENARIOS_BASELINE), rng=random.Random(123)
        )
        df_run_2 = injecter_anomalies_fenetres(
            df_normal, scenarios=list(SCENARIOS_BASELINE), rng=random.Random(123)
        )
        pd.testing.assert_frame_equal(df_run_1, df_run_2)
        self.assertEqual(
            set(df_run_1["type_anomalie_reelle"].dropna().unique()),
            set(SCENARIOS_BASELINE),
        )

    def test_generer_anomalies_capteurs_bout_en_bout_sur_les_5_scenarios(self):
        df_vide = pd.DataFrame(columns=["capteur", "valeur"])
        df_vide.index = pd.DatetimeIndex([], name="timestamp")

        df_capteurs = generer_anomalies_capteurs(
            df_vide,
            scenarios=list(SCENARIOS_BASELINE),
            jour_reference=pd.Timestamp("2026-01-01"),
            rng=random.Random(12),
        )
        df_fenetres = construire_dataframe_fenetres(df_capteurs)
        df_eval = execute_Baseline(df_fenetres)
        types_detectes = set(df_eval["type_anomalie_baseline"].dropna().unique())
        self.assertEqual(types_detectes, set(SCENARIOS_BASELINE))


if __name__ == "__main__":
    unittest.main()
