import os
import sys
import unittest
from pathlib import Path

os.environ["VIGIEHOME_DATABASE_URL"] = "sqlite://"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Sources"))

from unittest.mock import patch

import pandas as pd
from fastapi import Response
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import api
from DB import (
    Alerte,
    Base,
    Notification,
    PersonneSurveillee,
    Proche,
    RoleUtilisateur,
    Utilisateur,
)
from ML import SCENARIOS_BASELINE, execute_Baseline
from gestion.alertes import ANOMALIE_LIBELLES, ANOMALIE_SEVERITE
from main import executer_pipeline_baseline
from traitement import construire_dataframe_fenetres


class FakeEmailSender:
    def __init__(self):
        self.sent = []

    def send(self, canal, destinataire, sujet, contenu):
        self.sent.append((canal, destinataire, sujet, contenu))


def make_events_df(evenements: list[tuple[str, str, str]]) -> pd.DataFrame:
    df = pd.DataFrame(evenements, columns=["timestamp", "capteur", "valeur"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.set_index("timestamp").sort_index()


class BaselineIntegrationTests(unittest.TestCase):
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
        self.session = self.Session()
        self.personne_id = self._creer_personne(avec_proche=True)

    def tearDown(self):
        self.session.close()

    def _creer_personne(self, avec_proche: bool = True) -> int:
        user = Utilisateur(
            nom="Dupont",
            prenom="Jeanne",
            role=RoleUtilisateur.PERSONNE_SURVEILLEE,
        )
        self.session.add(user)
        self.session.flush()
        personne = PersonneSurveillee(utilisateur_id=user.id)
        self.session.add(personne)
        self.session.flush()

        if avec_proche:
            proche_user = Utilisateur(
                nom="Dupont",
                prenom="Marc",
                role=RoleUtilisateur.PROCHE_AIDANT,
            )
            self.session.add(proche_user)
            self.session.flush()
            self.session.add(
                Proche(
                    utilisateur_id=proche_user.id,
                    personne_surveillee_id=personne.id,
                    courriel="marc@example.test",
                    numero="5550199",
                    type_notification="courriel",
                    priorite=1,
                )
            )

        self.session.commit()
        return personne.id

    def test_scenarios_registry_matches_baseline_exactly(self):
        baseline_set = set(SCENARIOS_BASELINE)
        self.assertEqual(len(baseline_set), 5)
        self.assertEqual(set(ANOMALIE_SEVERITE.keys()), baseline_set)
        self.assertEqual(set(ANOMALIE_LIBELLES.keys()), baseline_set)
        self.assertNotIn("sejour_inhabituel", ANOMALIE_SEVERITE)

    def test_normal_day_triggers_no_alert(self):
        events = [
            # Matin en cuisine (8h00)
            ("2010-11-04 08:05:00", "M018", "ON"),
            ("2010-11-04 08:08:00", "M018", "OFF"),
            # Salon à 10h00
            ("2010-11-04 10:05:00", "M021", "ON"),
            ("2010-11-04 10:10:00", "M021", "OFF"),
            # Midi en cuisine (12h30)
            ("2010-11-04 12:35:00", "M019", "ON"),
            ("2010-11-04 12:40:00", "M019", "OFF"),
            # Salon à 15h00
            ("2010-11-04 15:05:00", "M022", "ON"),
            ("2010-11-04 15:10:00", "M022", "OFF"),
            # Soir en cuisine (18h30)
            ("2010-11-04 18:35:00", "M018", "ON"),
            ("2010-11-04 18:40:00", "M018", "OFF"),
        ]
        sender = FakeEmailSender()
        sortie = executer_pipeline_baseline(
            make_events_df(events),
            personne_surveillee_id=self.personne_id,
            db_session=self.session,
            sender=sender,
        )

        self.assertEqual(sortie["alertes_detectees"], [])
        self.assertEqual(self.session.query(Alerte).count(), 0)
        self.assertEqual(len(sender.sent), 0)

    def test_scenario_1_inactivite_prolongee_ignores_temperature_sensors(self):
        events = [
            ("2010-11-04 08:05:00", "M018", "ON"),
            ("2010-11-04 08:10:00", "M018", "OFF"),
            # Capteurs température pendant l'inactivité : ne doivent pas réinitialiser l'inactivité
            ("2010-11-04 09:30:00", "T001", "21.5"),
            ("2010-11-04 11:00:00", "T002", "21.6"),
            ("2010-11-04 12:30:00", "T001", "21.7"),
            # Reprise d'activité à 14h00 (> 5h sans mouvement)
            ("2010-11-04 14:05:00", "M021", "ON"),
            ("2010-11-04 14:08:00", "M021", "OFF"),
        ]
        sender = FakeEmailSender()
        sortie = executer_pipeline_baseline(
            make_events_df(events),
            personne_surveillee_id=self.personne_id,
            db_session=self.session,
            sender=sender,
        )

        types = [a["type_anomalie"] for a in sortie["alertes_detectees"]]
        self.assertIn("inactivite_prolongee", types)
        alerte = (
            self.session.query(Alerte)
            .filter(Alerte.type_anomalie == "inactivite_prolongee")
            .one()
        )
        self.assertEqual(alerte.severite, "eleve")
        self.assertEqual(len(sender.sent), 1)

    def test_scenario_2_activite_nocturne(self):
        events = []
        for minute in range(0, 24, 2):
            events.append((f"2010-11-04 03:{minute:02d}:00", "M001", "ON"))
            events.append((f"2010-11-04 03:{minute:02d}:30", "M001", "OFF"))

        sender = FakeEmailSender()
        sortie = executer_pipeline_baseline(
            make_events_df(events),
            personne_surveillee_id=self.personne_id,
            db_session=self.session,
            sender=sender,
        )

        types = [a["type_anomalie"] for a in sortie["alertes_detectees"]]
        self.assertEqual(types, ["activite_nocturne"])
        alerte = self.session.query(Alerte).one()
        self.assertEqual(alerte.severite, "moyen")

    def test_scenario_3_sortie_inhabituelle_with_door_sensor(self):
        # Même si la personne traverse le couloir avant d'ouvrir D001 la nuit,
        # la fenêtre doit faire remonter Porte_Entree pour la baseline.
        events = [
            ("2010-11-04 02:10:00", "M030", "ON"),
            ("2010-11-04 02:10:20", "M030", "OFF"),
            ("2010-11-04 02:10:25", "D001", "OPEN"),
            ("2010-11-04 02:10:30", "D001", "CLOSE"),
        ]
        sender = FakeEmailSender()
        sortie = executer_pipeline_baseline(
            make_events_df(events),
            personne_surveillee_id=self.personne_id,
            db_session=self.session,
            sender=sender,
        )

        self.assertEqual(
            sortie["fenetres"].loc[0, "piece_dominante"], "Porte_Entree"
        )
        types = [a["type_anomalie"] for a in sortie["alertes_detectees"]]
        self.assertEqual(types, ["sortie_inhabituelle"])
        alerte = self.session.query(Alerte).one()
        self.assertEqual(alerte.severite, "eleve")

    def test_scenario_4_activite_excessive_iqr(self):
        events = [
            # Passage initial en cuisine pour éviter routine_repas_absente
            ("2010-11-04 08:05:00", "M018", "ON"),
            ("2010-11-04 08:06:00", "M018", "OFF"),
        ]
        # 5 fenêtres normales dans le Salon (2 activations chacune)
        for idx, heure in enumerate(["09:00", "09:30", "10:00", "10:30", "11:00"]):
            hh, mm = map(int, heure.split(":"))
            events.append((f"2010-11-04 {hh:02d}:{mm + 1:02d}:00", "M021", "ON"))
            events.append((f"2010-11-04 {hh:02d}:{mm + 1:02d}:20", "M021", "OFF"))
            events.append((f"2010-11-04 {hh:02d}:{mm + 5:02d}:00", "M022", "ON"))
            events.append((f"2010-11-04 {hh:02d}:{mm + 5:02d}:20", "M022", "OFF"))
        # 1 fenêtre excessive dans le Salon (20 activations)
        for sec_idx in range(20):
            events.append((f"2010-11-04 11:31:{sec_idx * 2:02d}", "M021", "ON"))
            events.append((f"2010-11-04 11:31:{sec_idx * 2 + 1:02d}", "M021", "OFF"))

        sender = FakeEmailSender()
        sortie = executer_pipeline_baseline(
            make_events_df(events),
            personne_surveillee_id=self.personne_id,
            db_session=self.session,
            sender=sender,
        )

        types = [a["type_anomalie"] for a in sortie["alertes_detectees"]]
        self.assertIn("activite_excessive", types)
        alerte = (
            self.session.query(Alerte)
            .filter(Alerte.type_anomalie == "activite_excessive")
            .one()
        )
        self.assertEqual(alerte.severite, "faible")

    def test_scenario_5_routine_repas_absente(self):
        events = [
            # Passage en cuisine à 8h00
            ("2010-11-04 08:05:00", "M018", "ON"),
            ("2010-11-04 08:08:00", "M018", "OFF"),
        ]
        # Activité régulière dans le Salon toutes les 2h jusqu'à 18h (donc pas d'inactivité > 4h)
        # mais aucun retour en Cuisine pendant > 8h !
        for heure in (10, 12, 14, 16, 18):
            events.append((f"2010-11-04 {heure:02d}:05:00", "M021", "ON"))
            events.append((f"2010-11-04 {heure:02d}:10:00", "M021", "OFF"))

        sender = FakeEmailSender()
        sortie = executer_pipeline_baseline(
            make_events_df(events),
            personne_surveillee_id=self.personne_id,
            db_session=self.session,
            sender=sender,
        )

        types = [a["type_anomalie"] for a in sortie["alertes_detectees"]]
        self.assertIn("routine_repas_absente", types)
        alerte = (
            self.session.query(Alerte)
            .filter(Alerte.type_anomalie == "routine_repas_absente")
            .one()
        )
        self.assertEqual(alerte.severite, "moyen")

    def test_person_without_caregiver_and_deduplication(self):
        personne_sans_proche = self._creer_personne(avec_proche=False)
        events = [
            ("2010-11-04 02:15:00", "D001", "OPEN"),
            ("2010-11-04 02:15:05", "D001", "CLOSE"),
        ]
        df_brut = make_events_df(events)
        sender = FakeEmailSender()

        premier = executer_pipeline_baseline(
            df_brut,
            personne_surveillee_id=personne_sans_proche,
            db_session=self.session,
            sender=sender,
        )
        second = executer_pipeline_baseline(
            df_brut,
            personne_surveillee_id=personne_sans_proche,
            db_session=self.session,
            sender=sender,
        )

        self.assertFalse(premier["resultats_alertes"][0]["doublon"])
        self.assertEqual(premier["resultats_alertes"][0]["notifications"], [])
        self.assertTrue(second["resultats_alertes"][0]["doublon"])
        self.assertEqual(
            self.session.query(Alerte)
            .filter(Alerte.personne_surveillee_id == personne_sans_proche)
            .count(),
            1,
        )
        self.assertEqual(self.session.query(Notification).count(), 0)

    def test_empty_dataframe_is_handled_safely(self):
        df_vide = pd.DataFrame(columns=["capteur", "valeur"])
        df_vide.index = pd.DatetimeIndex([], name="timestamp")
        df_fenetres = construire_dataframe_fenetres(df_vide)
        df_eval = execute_Baseline(df_fenetres)
        self.assertTrue(df_eval.empty)
        self.assertIn("prediction_baseline", df_eval.columns)
        self.assertIn("type_anomalie_baseline", df_eval.columns)

    def test_api_endpoints_and_payloads_match_five_baseline_scenarios(self):
        sender = FakeEmailSender()
        with patch.object(api, "create_email_sender", return_value=sender):
            for scenario, severite_attendue in ANOMALIE_SEVERITE.items():
                resp = Response()
                payload = api.AlerteCreationPayload(
                    personne_surveillee_id=self.personne_id,
                    type_anomalie=scenario,
                    score_anomalie=0.85,
                    duree_estimee="1 h",
                )
                body = api.creer_alerte(payload, resp, self.session)
                self.assertEqual(resp.status_code, 201, msg=scenario)
                self.assertEqual(body["severite"], severite_attendue, msg=scenario)

            # Injection via /anomalies/inject (dédoublonnée car déjà active)
            resp_inject = Response()
            inject_body = api.injecter_anomalie(
                api.InjectionAnomaliePayload(
                    anomaly_type="sortie_inhabituelle",
                    duration=90,
                    room="Porte_Entree",
                ),
                resp_inject,
                self.session,
            )
            self.assertEqual(resp_inject.status_code, 200)
            self.assertTrue(inject_body["doublon"])

        with self.assertRaises(ValidationError):
            api.AlerteCreationPayload(
                personne_surveillee_id=self.personne_id,
                type_anomalie="sejour_inhabituel",
            )

        with self.assertRaises(ValidationError):
            api.InjectionAnomaliePayload(anomaly_type="sejour_inhabituel")


if __name__ == "__main__":
    unittest.main()
