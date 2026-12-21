import os
import sys
from pathlib import Path
from unittest.mock import patch

os.environ["VIGIEHOME_DATABASE_URL"] = "sqlite://"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Sources"))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import api
from DB import Base, get_db
from simulateur import MoteurReplay


class FakeEmailSender:
    def __init__(self):
        self.sent = []

    def send(self, canal, destinataire, sujet, contenu):
        self.sent.append((canal, destinataire, sujet, contenu))


def ecrire_aruba_synthetique(chemin: Path, nb_jours: int = 4) -> Path:
    """Écrit un petit fichier CASAS Aruba synthétique multi-jours pour tests."""
    lignes = []
    for jour in range(1, nb_jours + 1):
        date_str = f"2010-11-{jour:02d}"
        # Repas matin (8h05)
        lignes.append(f"{date_str} 08:05:00.000000 M018 ON")
        lignes.append(f"{date_str} 08:08:00.000000 M018 OFF")
        # Salon (10h05)
        lignes.append(f"{date_str} 10:05:00.000000 M021 ON")
        lignes.append(f"{date_str} 10:10:00.000000 M021 OFF")
        # Repas midi (12h05)
        lignes.append(f"{date_str} 12:05:00.000000 M019 ON")
        lignes.append(f"{date_str} 12:08:00.000000 M019 OFF")
        # Chambre (15h05)
        lignes.append(f"{date_str} 15:05:00.000000 M001 ON")
        lignes.append(f"{date_str} 15:09:00.000000 M001 OFF")
        # Repas soir (18h05)
        lignes.append(f"{date_str} 18:05:00.000000 M018 ON")
        lignes.append(f"{date_str} 18:09:00.000000 M018 OFF")

    # Ajoute une sortie inhabituelle à 02h15 le jour 2 pour tester le callback replay
    lignes.append("2010-11-02 02:15:00.000000 D001 OPEN")
    lignes.append("2010-11-02 02:15:05.000000 D001 CLOSE")

    chemin.write_text("\n".join(sorted(lignes)) + "\n", encoding="utf-8")
    return chemin


@pytest.fixture()
def client_et_moteur(tmp_path):
    fichier_aruba = ecrire_aruba_synthetique(tmp_path / "aruba_test.txt", nb_jours=4)
    moteur = MoteurReplay(chemin=fichier_aruba)

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(bind=engine)
    Base.metadata.create_all(engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app_orig_sim = api.simulateur
    api.app.dependency_overrides[get_db] = override_get_db
    api.simulateur = moteur
    sender = FakeEmailSender()

    try:
        with patch.object(api, "create_email_sender", return_value=sender):
            client = TestClient(api.app)
            yield client, moteur, sender
    finally:
        moteur.pause()
        moteur._arret.set()
        api.simulateur = app_orig_sim
        api.app.dependency_overrides.clear()
        engine.dispose()


def test_moteur_replay_chargement_paresseux_et_controles(tmp_path):
    fichier_aruba = ecrire_aruba_synthetique(tmp_path / "aruba_sim.txt", nb_jours=4)
    temps_fictif = [0.0]
    callbacks_recus = []

    moteur = MoteurReplay(
        chemin=fichier_aruba,
        callback_alerte=lambda *args: callbacks_recus.append(args),
        horloge=lambda: temps_fictif[0],
        sommeil=lambda _: None,
    )

    try:
        # Chargement paresseux avant tout démarrage (pour l'onglet Performances IA)
        metriques = moteur.metriques_modele()
        assert len(metriques) == 3
        assert [m["model"] for m in metriques] == [
            "Baseline",
            "Isolation Forest",
            "One-Class SVM",
        ]
        dist = moteur.distribution_scores()
        assert set(dist.keys()) == {"bins", "normal", "anormal"}
        assert len(dist["bins"]) == 10

        # Changement de vitesse et de seuil
        etat_vitesse = moteur.changer_vitesse(60)
        assert etat_vitesse["speed"] == 60
        with pytest.raises(ValueError):
            moteur.changer_vitesse(99)

        etat_seuil = moteur.changer_seuil(0.55)
        assert etat_seuil["threshold"] == 0.55
        with pytest.raises(ValueError):
            moteur.changer_seuil(1.5)

        # Démarrage, traitement des événements jusqu'à l'anomalie D001, pause et reset
        etat_run = moteur.demarrer()
        assert etat_run["running"] is True
        with moteur._verrou:
            moteur._temps_simule = moteur._dernier_timestamp
            callbacks = moteur._traiter_evenements()
        for cb in callbacks:
            moteur._executer_callback(cb)

        assert len(moteur.evenements()) > 0
        assert any(cb[0] == "sortie_inhabituelle" for cb in callbacks_recus)

        etat_pause = moteur.pause()
        assert etat_pause["running"] is False

        etat_reset = moteur.reinitialiser()
        assert etat_reset["running"] is False
        assert moteur.evenements() == []
    finally:
        moteur.pause()
        moteur._arret.set()


def test_moteur_replay_fichier_absent_ne_plante_pas_les_metriques(tmp_path):
    moteur = MoteurReplay(chemin=tmp_path / "inexistant.txt")
    assert moteur.metriques_modele() == []
    dist = moteur.distribution_scores()
    assert set(dist.keys()) == {"bins", "normal", "anormal"}
    assert sum(dist["normal"]) == 0
    assert sum(dist["anormal"]) == 0


def test_api_crud_personnes_et_proches(client_et_moteur):
    client, _, _ = client_et_moteur

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/personnes").json() == []

    # CRUD Personnes
    r_create = client.post(
        "/personnes",
        json={
            "nom": "Durand",
            "prenom": "Claire",
            "age": 78,
            "adresse": "12 rue des Fleurs",
            "notes": "Vit seule",
        },
    )
    assert r_create.status_code == 201
    personne_id = r_create.json()["id"]

    r_list = client.get("/personnes")
    assert len(r_list.json()) == 1
    assert r_list.json()[0]["age"] == 78
    assert r_list.json()[0]["adresse"] == "12 rue des Fleurs"
    assert r_list.json()[0]["notes"] == "Vit seule"

    r_put = client.put(
        f"/personnes/{personne_id}",
        json={
            "nom": "Durand",
            "prenom": "Marie",
            "age": 79,
            "adresse": "34 avenue Centrale",
            "notes": "Nouvelle note",
        },
    )
    assert r_put.status_code == 200
    assert r_put.json()["prenom"] == "Marie"
    assert r_put.json()["age"] == 79
    assert r_put.json()["adresse"] == "34 avenue Centrale"
    assert r_put.json()["notes"] == "Nouvelle note"
    assert client.put("/personnes/9999", json={"nom": "X", "prenom": "Y"}).status_code == 404

    # CRUD Proches
    r_proche = client.post(
        "/proches",
        json={
            "nom": "Durand",
            "prenom": "Luc",
            "personne_surveillee_id": personne_id,
            "courriel": "luc@example.test",
            "numero": "555-0101",
            "type_notification": "courriel",
            "priorite": 1,
        },
    )
    assert r_proche.status_code == 201
    proche_id = r_proche.json()["id"]
    assert len(client.get("/proches").json()) == 1

    r_put_proche = client.put(
        f"/proches/{proche_id}",
        json={
            "nom": "Durand",
            "prenom": "Luc",
            "personne_surveillee_id": personne_id,
            "courriel": "luc.pro@example.test",
            "numero": "555-0102",
            "type_notification": "courriel",
            "priorite": 2,
        },
    )
    assert r_put_proche.status_code == 200
    assert client.delete(f"/proches/{proche_id}").status_code == 200
    assert client.delete(f"/proches/{proche_id}").status_code == 404

    assert client.delete(f"/personnes/{personne_id}").status_code == 200
    assert client.delete(f"/personnes/{personne_id}").status_code == 404


def test_api_simulation_realtime_model_et_alertes(client_et_moteur):
    client, _, sender = client_et_moteur

    # Personne + proche pour tester alertes et injection
    p_id = client.post("/personnes", json={"nom": "Martin", "prenom": "Alice"}).json()["id"]
    client.post(
        "/proches",
        json={
            "nom": "Martin",
            "prenom": "Paul",
            "personne_surveillee_id": p_id,
            "courriel": "paul@example.test",
            "numero": "555-0200",
            "type_notification": "courriel",
            "priorite": 1,
        },
    )

    # Routes /model/* disponibles avant même /simulation/start (chargement paresseux)
    r_metrics = client.get("/model/metrics")
    assert r_metrics.status_code == 200
    assert [m["model"] for m in r_metrics.json()] == [
        "Baseline",
        "Isolation Forest",
        "One-Class SVM",
    ]

    r_dist = client.get("/model/scores-distribution")
    assert r_dist.status_code == 200
    assert set(r_dist.json().keys()) == {"bins", "normal", "anormal"}

    r_thresh = client.put("/model/threshold", json={"threshold": 0.6})
    assert r_thresh.status_code == 200
    assert r_thresh.json()["threshold"] == 0.6

    # Routes /simulation/*, /realtime/state et /events
    assert client.post("/simulation/speed", json={"speed": 10}).status_code == 200
    r_start = client.post("/simulation/start")
    assert r_start.status_code == 200
    assert r_start.json()["running"] is True

    r_state = client.get("/realtime/state")
    assert r_state.status_code == 200
    assert "current_score" in r_state.json()

    r_events = client.get("/events")
    assert r_events.status_code == 200
    assert isinstance(r_events.json(), list)

    assert client.post("/simulation/pause").json()["running"] is False
    assert client.post("/simulation/reset").json()["running"] is False

    # Routes /alerts (POST, dédoublonnage, GET, PATCH), /anomalies/inject et /notifications
    r_post_alert = client.post(
        "/alerts",
        json={
            "personne_surveillee_id": p_id,
            "type_anomalie": "inactivite_prolongee",
            "score_anomalie": 0.94,
            "duree_estimee": "4 h 30",
        },
    )
    assert r_post_alert.status_code == 201
    assert r_post_alert.json()["severite"] == "eleve"
    assert len(sender.sent) == 1

    r_dup_alert = client.post(
        "/alerts",
        json={
            "personne_surveillee_id": p_id,
            "type_anomalie": "inactivite_prolongee",
            "score_anomalie": 0.95,
            "duree_estimee": "5 h",
        },
    )
    assert r_dup_alert.status_code == 200
    assert r_dup_alert.json()["doublon"] is True
    assert len(sender.sent) == 1

    r_inject = client.post(
        "/anomalies/inject",
        json={"anomaly_type": "activite_nocturne", "duration": 45, "room": "Chambre"},
    )
    assert r_inject.status_code == 201
    alerte_id = r_inject.json()["id"]
    assert len(sender.sent) == 2

    r_realtime = client.get("/realtime/state")
    assert r_realtime.status_code == 200
    etat = r_realtime.json()
    assert etat["status"] == "Anomalie"
    assert etat["current_score"] == 0.78
    assert etat["active_room"] == "Chambre"
    assert etat["score_history"][-1]["score"] == 0.78

    r_alerts = client.get("/alerts")
    assert r_alerts.status_code == 200
    assert any(a["id"] == alerte_id for a in r_alerts.json())

    r_patch = client.patch(f"/alerts/{alerte_id}", json={"statut": "acquittee"})
    assert r_patch.status_code == 200
    assert r_patch.json()["nouveau_statut"] == "acquittee"

    r_notifs = client.get("/notifications")
    assert r_notifs.status_code == 200
    assert len(r_notifs.json()) >= 2
