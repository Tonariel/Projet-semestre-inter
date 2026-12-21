import enum
import os
from datetime import datetime
from pathlib import Path
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey, Enum, inspect, text
from sqlalchemy.orm import sessionmaker, declarative_base, relationship
from sqlalchemy.pool import StaticPool

# Pointe toujours vers maison_intelligente.db à la racine du projet
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "maison_intelligente.db"

DATABASE_URL = os.getenv("VIGIEHOME_DATABASE_URL", f"sqlite:///{DB_PATH}")
engine_options = {}
if DATABASE_URL.startswith("sqlite"):
    engine_options["connect_args"] = {"check_same_thread": False}
    if DATABASE_URL in {"sqlite://", "sqlite:///:memory:"}:
        engine_options["poolclass"] = StaticPool

engine = create_engine(DATABASE_URL, echo=False, **engine_options)

Base = declarative_base()


class RoleUtilisateur(enum.Enum):
    PERSONNE_SURVEILLEE = "personne surveillée"
    PROCHE_AIDANT = "proche aidant"
    ADMINISTRATEUR = "administrateur"


class Utilisateur(Base):
    __tablename__ = "utilisateurs"

    id = Column(Integer, primary_key=True)
    nom = Column(String)
    prenom = Column(String)
    role = Column(
        Enum(RoleUtilisateur),
        nullable=False,
        default=RoleUtilisateur.PERSONNE_SURVEILLEE,
    )


class Administrateur(Base):
    __tablename__ = "administrateurs"

    id = Column(Integer, primary_key=True)
    courriel = Column(String, unique=True, nullable=False)
    utilisateur_id = Column(Integer, ForeignKey("utilisateurs.id"))
    utilisateur = relationship("Utilisateur")


class PersonneSurveillee(Base):
    __tablename__ = "personnes_surveillees"

    id = Column(Integer, primary_key=True)
    utilisateur_id = Column(Integer, ForeignKey("utilisateurs.id"))
    age = Column(Integer)
    adresse = Column(String)
    notes = Column(String)
    utilisateur = relationship("Utilisateur")
    proches = relationship(
        "Proche",
        back_populates="personne_surveillee",
        cascade="all, delete-orphan",
    )
    alertes = relationship("Alerte", back_populates="personne_surveillee")


class Proche(Base):
    __tablename__ = "proches"

    id = Column(Integer, primary_key=True)
    utilisateur_id = Column(Integer, ForeignKey("utilisateurs.id"))
    personne_surveillee_id = Column(Integer, ForeignKey("personnes_surveillees.id"))

    utilisateur = relationship("Utilisateur")
    personne_surveillee = relationship("PersonneSurveillee", back_populates="proches")
    notifications = relationship("Notification", back_populates="proche")

    courriel = Column(String, nullable=False)
    numero = Column(String)
    type_notification = Column(String, default="courriel")
    priorite = Column(Integer, default=1)


class Alerte(Base):
    __tablename__ = "alertes"

    id = Column(Integer, primary_key=True)
    personne_surveillee_id = Column(Integer, ForeignKey("personnes_surveillees.id"))
    type_anomalie = Column(String, nullable=False)
    severite = Column(String, default="moyen")  # faible, moyen, eleve
    score_anomalie = Column(Float, default=0.0)
    debut = Column(DateTime, default=datetime.now)
    duree_estimee = Column(String, default="N/A")
    statut = Column(String, default="active")  # active, acquittee, faux_positif
    message = Column(String)
    horodatage = Column(DateTime, default=datetime.now)

    personne_surveillee = relationship("PersonneSurveillee", back_populates="alertes")
    notifications = relationship("Notification", back_populates="alerte")


class Notification(Base):
    __tablename__ = "notifications"

    id = Column(Integer, primary_key=True)
    alerte_id = Column(Integer, ForeignKey("alertes.id"))
    proche_id = Column(Integer, ForeignKey("proches.id"))
    canal = Column(String, default="courriel")
    destinataire = Column(String)
    statut = Column(String, default="en_attente")  # en_attente, envoyee, echec
    horodatage = Column(DateTime, default=datetime.now)

    alerte = relationship("Alerte", back_populates="notifications")
    proche = relationship("Proche", back_populates="notifications")


# Crée les tables manquantes sans écraser les données existantes
Base.metadata.create_all(engine)

# Ajoute les colonnes introduites après la création d'une base existante.
colonnes_personnes = {
    col["name"] for col in inspect(engine).get_columns("personnes_surveillees")
}
colonnes_personnes_manquantes = {
    "age": "INTEGER",
    "adresse": "VARCHAR",
    "notes": "VARCHAR",
}
with engine.begin() as connexion:
    for nom_colonne, type_colonne in colonnes_personnes_manquantes.items():
        if nom_colonne not in colonnes_personnes:
            connexion.execute(
                text(
                    f"ALTER TABLE personnes_surveillees "
                    f"ADD COLUMN {nom_colonne} {type_colonne}"
                )
            )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
session = SessionLocal()  # Conservé pour la compatibilité avec Sources/gestion/


def get_db():
    """Fournit une session SQL propre pour chaque requête FastAPI."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
