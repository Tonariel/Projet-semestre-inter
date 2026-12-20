import os
import random
import sys
import unittest
from datetime import datetime
from pathlib import Path

os.environ["VIGIEHOME_DATABASE_URL"] = "sqlite://"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Sources"))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from DB import Alerte, Base, PersonneSurveillee, Utilisateur
from traitement import ERREURS_SIMULEES, erreur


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


if __name__ == "__main__":
    unittest.main()
