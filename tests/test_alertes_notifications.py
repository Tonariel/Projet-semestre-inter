import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["VIGIEHOME_DATABASE_URL"] = "sqlite://"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Sources"))

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from DB import (
    Alerte,
    Base,
    Notification,
    PersonneSurveillee,
    Proche,
    RoleUtilisateur,
    Utilisateur,
    get_db,
)
from api import app
from gestion.notifications import NotificationDeliveryError, SMTPEmailSender
import api


class FakeEmailSender:
    def __init__(self, error=None):
        self.error = error
        self.sent = []

    def send(self, canal, destinataire, sujet, contenu):
        self.sent.append((canal, destinataire, sujet, contenu))
        if self.error:
            raise self.error


class AlertNotificationIntegrationTests(unittest.TestCase):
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
        app.dependency_overrides[get_db] = self.override_get_db
        self.client = TestClient(app)
        self.personne_id, self.proche_id = self.create_personne_et_proche()

    def tearDown(self):
        app.dependency_overrides.clear()

    def override_get_db(self):
        session = self.Session()
        try:
            yield session
        finally:
            session.close()

    def create_personne_et_proche(self):
        session = self.Session()
        personne_user = Utilisateur(
            nom="Martin",
            prenom="Alice",
            role=RoleUtilisateur.PERSONNE_SURVEILLEE,
        )
        session.add(personne_user)
        session.flush()
        personne = PersonneSurveillee(utilisateur_id=personne_user.id)
        session.add(personne)
        session.flush()

        proche_user = Utilisateur(
            nom="Martin",
            prenom="Paul",
            role=RoleUtilisateur.PROCHE_AIDANT,
        )
        session.add(proche_user)
        session.flush()
        proche = Proche(
            utilisateur_id=proche_user.id,
            personne_surveillee_id=personne.id,
            courriel="paul@example.test",
            numero="5550100",
            type_notification="courriel",
            priorite=1,
        )
        session.add(proche)
        session.commit()
        ids = (personne.id, proche.id)
        session.close()
        return ids

    def alert_payload(self):
        return {
            "personne_surveillee_id": self.personne_id,
            "type_anomalie": "inactivite_prolongee",
            "score_anomalie": 0.91,
            "duree_estimee": "4 h",
        }

    def test_post_alert_creates_alert_and_sends_email(self):
        sender = FakeEmailSender()
        with patch.object(api, "create_email_sender", return_value=sender):
            response = self.client.post("/alerts", json=self.alert_payload())

        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertEqual(body["severite"], "eleve")
        self.assertIn("Alice Martin", body["message"])
        self.assertEqual(body["notifications"][0]["statut"], "envoyee")
        self.assertEqual(sender.sent[0][1], "paul@example.test")
        listed_alert = self.client.get("/alerts").json()[0]
        listed_notification = self.client.get("/notifications").json()[0]
        self.assertEqual(listed_alert["personne"], "Alice Martin")
        self.assertEqual(listed_notification["proche_aidant"], "Paul Martin")
        self.assertEqual(listed_notification["message"], body["message"])

        session = self.Session()
        self.assertEqual(session.query(Alerte).count(), 1)
        notification = session.query(Notification).one()
        self.assertEqual(notification.proche_id, self.proche_id)
        self.assertEqual(notification.statut, "envoyee")
        session.close()

    def test_repeated_active_alert_does_not_send_duplicate_notification(self):
        sender = FakeEmailSender()
        with patch.object(api, "create_email_sender", return_value=sender):
            first = self.client.post("/alerts", json=self.alert_payload())
            repeated = self.client.post("/alerts", json=self.alert_payload())

        self.assertEqual(first.status_code, 201)
        self.assertEqual(repeated.status_code, 200)
        self.assertTrue(repeated.json()["doublon"])
        self.assertEqual(len(sender.sent), 1)

        session = self.Session()
        self.assertEqual(session.query(Alerte).count(), 1)
        self.assertEqual(session.query(Notification).count(), 1)
        session.close()

    def test_severity_defaults_cover_all_five_baseline_scenarios(self):
        sender = FakeEmailSender()
        attendus = {
            "inactivite_prolongee": "eleve",
            "sortie_inhabituelle": "eleve",
            "activite_nocturne": "moyen",
            "routine_repas_absente": "moyen",
            "activite_excessive": "faible",
        }
        with patch.object(api, "create_email_sender", return_value=sender):
            for type_anomalie, severite_attendue in attendus.items():
                payload = self.alert_payload()
                payload["type_anomalie"] = type_anomalie
                response = self.client.post("/alerts", json=payload)
                self.assertEqual(response.status_code, 201, msg=type_anomalie)
                self.assertEqual(
                    response.json()["severite"], severite_attendue, msg=type_anomalie
                )

    def test_removed_scenario_sejour_inhabituel_is_rejected(self):
        payload = self.alert_payload()
        payload["type_anomalie"] = "sejour_inhabituel"
        response = self.client.post("/alerts", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_inject_endpoint_supports_baseline_scenarios_only(self):
        sender = FakeEmailSender()
        with patch.object(api, "create_email_sender", return_value=sender):
            ok_resp = self.client.post(
                "/anomalies/inject",
                json={
                    "anomaly_type": "sortie_inhabituelle",
                    "duration": 90,
                    "room": "Porte_Entree",
                },
            )
            bad_resp = self.client.post(
                "/anomalies/inject",
                json={"anomaly_type": "sejour_inhabituel"},
            )

        self.assertEqual(ok_resp.status_code, 201)
        self.assertEqual(ok_resp.json()["type_anomalie"], "sortie_inhabituelle")
        self.assertEqual(ok_resp.json()["severite"], "eleve")
        self.assertEqual(ok_resp.json()["duree_estimee"], "1 h 30")
        self.assertEqual(bad_resp.status_code, 422)

    def test_delivery_failure_is_reported_and_saved(self):
        sender = FakeEmailSender(NotificationDeliveryError("SMTP indisponible"))
        with patch.object(api, "create_email_sender", return_value=sender):
            response = self.client.post("/alerts", json=self.alert_payload())

        self.assertEqual(response.status_code, 201)
        delivery = response.json()["notifications"][0]
        self.assertEqual(delivery["statut"], "echec")
        self.assertIn("SMTP indisponible", delivery["erreur"])

        session = self.Session()
        self.assertEqual(session.query(Alerte).count(), 1)
        self.assertEqual(session.query(Notification).one().statut, "echec")
        session.close()

    def test_unknown_person_is_rejected(self):
        payload = self.alert_payload()
        payload["personne_surveillee_id"] = 9999
        response = self.client.post("/alerts", json=payload)

        self.assertEqual(response.status_code, 404)
        session = self.Session()
        self.assertEqual(session.query(Alerte).count(), 0)
        session.close()

    def test_alert_status_can_be_updated(self):
        sender = FakeEmailSender()
        with patch.object(api, "create_email_sender", return_value=sender):
            created = self.client.post("/alerts", json=self.alert_payload())
        response = self.client.patch(
            f"/alerts/{created.json()['id']}",
            json={"statut": "acquittee"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["nouveau_statut"], "acquittee")


class SMTPEmailSenderTests(unittest.TestCase):
    def test_sends_message_using_configured_smtp(self):
        settings = {
            "VIGIEHOME_SMTP_HOST": "localhost",
            "VIGIEHOME_SMTP_PORT": "1025",
            "VIGIEHOME_SMTP_FROM": "vigie@example.test",
            "VIGIEHOME_SMTP_STARTTLS": "false",
        }
        with patch.dict(os.environ, settings), patch(
            "gestion.notifications.smtplib.SMTP"
        ) as smtp:
            sender = SMTPEmailSender()
            sender.send(
                "courriel",
                "proche@example.test",
                "Alerte",
                "Message de test",
            )

        smtp.return_value.__enter__.return_value.send_message.assert_called_once()

    def test_missing_smtp_configuration_fails_explicitly(self):
        with patch.dict(os.environ, {}, clear=True):
            sender = SMTPEmailSender()

        with self.assertRaisesRegex(NotificationDeliveryError, "non configuré"):
            sender.send("courriel", "proche@example.test", "Alerte", "Message")


if __name__ == "__main__":
    unittest.main()
