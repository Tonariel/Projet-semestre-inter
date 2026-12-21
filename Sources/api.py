from datetime import datetime
from typing import Literal, Optional
from fastapi import FastAPI, Depends, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from DB import (
    get_db,
    RoleUtilisateur,
    Utilisateur,
    PersonneSurveillee,
    Proche,
    Alerte,
    Notification,
    SessionLocal,
)
from gestion.alertes import (
    ANOMALIE_SEVERITE,
    GestionnaireAlertes,
    PersonneSurveilleeIntrouvable,
)
from gestion.notifications import SMTPEmailSender
from simulateur import simulateur

TypeAnomalieBaseline = Literal[
    "inactivite_prolongee",
    "activite_nocturne",
    "sortie_inhabituelle",
    "activite_excessive",
    "routine_repas_absente",
]

SCORE_INJECTION_PAR_SEVERITE = {
    "eleve": 0.92,
    "moyen": 0.78,
    "faible": 0.65,
}

app = FastAPI(title="VigieHome API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PersonnePayload(BaseModel):
    nom: str
    prenom: str
    age: Optional[int] = Field(default=None, ge=0)
    adresse: Optional[str] = None
    notes: Optional[str] = None


class ProchePayload(BaseModel):
    nom: str
    prenom: str
    personne_surveillee_id: int
    courriel: str
    numero: Optional[str] = ""
    type_notification: Optional[str] = "courriel"
    priorite: Optional[int] = 1


class AlerteStatutPayload(BaseModel):
    statut: Literal["acquittee", "faux_positif"]


class AlerteCreationPayload(BaseModel):
    personne_surveillee_id: int
    type_anomalie: TypeAnomalieBaseline
    score_anomalie: float = 0.0
    debut: Optional[datetime] = None
    duree_estimee: Optional[str] = None
    severite: Optional[Literal["faible", "moyen", "eleve"]] = None


class InjectionAnomaliePayload(BaseModel):
    anomaly_type: TypeAnomalieBaseline
    duration: Optional[int] = None
    room: Optional[str] = None
    personne_surveillee_id: Optional[int] = None


class SimulationSpeedPayload(BaseModel):
    speed: Literal[1, 5, 10, 60]


class ModelThresholdPayload(BaseModel):
    threshold: float = Field(ge=0.0, le=1.0)


def formater_duree_minutes(minutes: Optional[int]) -> Optional[str]:
    if minutes is None or minutes <= 0:
        return None
    heures, reste = divmod(minutes, 60)
    if heures and reste:
        return f"{heures} h {reste:02d}"
    if heures:
        return f"{heures} h"
    return f"{reste} min"


def create_email_sender():
    return SMTPEmailSender()


def nom_complet(utilisateur: Optional[Utilisateur]) -> str:
    if not utilisateur:
        return ""
    return " ".join(part for part in (utilisateur.prenom, utilisateur.nom) if part)


def creer_alerte_replay(
    type_anomalie: str,
    score_anomalie: float,
    debut: datetime,
    duree_estimee: str,
    piece: Optional[str],
) -> None:
    """Crée une alerte SQLAlchemy lorsqu'un épisode est détecté par le replay."""
    db = SessionLocal()
    try:
        personne = (
            db.query(PersonneSurveillee)
            .order_by(PersonneSurveillee.id.asc())
            .first()
        )
        if personne is None:
            return

        GestionnaireAlertes(db, sender=create_email_sender()).creer_depuis_prediction(
            personne_surveillee_id=personne.id,
            type_anomalie=type_anomalie,
            score_anomalie=score_anomalie,
            debut=debut,
            duree_estimee=duree_estimee,
        )
    finally:
        db.close()


simulateur.configurer_callback_alerte(creer_alerte_replay)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/personnes")
def lister_personnes(db: Session = Depends(get_db)):
    personnes = db.query(PersonneSurveillee).all()
    return [
        {
            "id": p.id,
            "utilisateur_id": p.utilisateur_id,
            "nom": p.utilisateur.nom if p.utilisateur else "",
            "prenom": p.utilisateur.prenom if p.utilisateur else "",
            "age": p.age,
            "adresse": p.adresse,
            "notes": p.notes,
            "nb_proches": len(p.proches),
        }
        for p in personnes
    ]


@app.post("/personnes", status_code=201)
def creer_personne(payload: PersonnePayload, db: Session = Depends(get_db)):
    user = Utilisateur(
        nom=payload.nom,
        prenom=payload.prenom,
        role=RoleUtilisateur.PERSONNE_SURVEILLEE,
    )
    db.add(user)
    db.flush()

    personne = PersonneSurveillee(
        utilisateur_id=user.id,
        age=payload.age,
        adresse=payload.adresse,
        notes=payload.notes,
    )
    db.add(personne)
    db.commit()
    db.refresh(personne)

    return {
        "id": personne.id,
        "utilisateur_id": user.id,
        "nom": user.nom,
        "prenom": user.prenom,
        "age": personne.age,
        "adresse": personne.adresse,
        "notes": personne.notes,
        "nb_proches": 0,
    }


@app.put("/personnes/{personne_id}")
def modifier_personne(
    personne_id: int,
    payload: PersonnePayload,
    db: Session = Depends(get_db),
):
    personne = (
        db.query(PersonneSurveillee)
        .filter(PersonneSurveillee.id == personne_id)
        .first()
    )
    if not personne:
        raise HTTPException(status_code=404, detail="Personne introuvable")

    if personne.utilisateur:
        personne.utilisateur.nom = payload.nom
        personne.utilisateur.prenom = payload.prenom
    personne.age = payload.age
    personne.adresse = payload.adresse
    personne.notes = payload.notes
    db.commit()

    return {
        "id": personne.id,
        "nom": payload.nom,
        "prenom": payload.prenom,
        "age": personne.age,
        "adresse": personne.adresse,
        "notes": personne.notes,
    }


@app.delete("/personnes/{personne_id}")
def supprimer_personne(personne_id: int, db: Session = Depends(get_db)):
    personne = (
        db.query(PersonneSurveillee)
        .filter(PersonneSurveillee.id == personne_id)
        .first()
    )
    if not personne:
        raise HTTPException(status_code=404, detail="Personne introuvable")

    user = personne.utilisateur
    db.delete(personne)
    if user:
        db.delete(user)
    db.commit()
    return {"status": "deleted", "id": personne_id}


@app.get("/proches")
def lister_proches(db: Session = Depends(get_db)):
    proches = db.query(Proche).order_by(Proche.priorite.asc()).all()
    return [
        {
            "id": pr.id,
            "utilisateur_id": pr.utilisateur_id,
            "personne_surveillee_id": pr.personne_surveillee_id,
            "nom": pr.utilisateur.nom if pr.utilisateur else "",
            "prenom": pr.utilisateur.prenom if pr.utilisateur else "",
            "courriel": pr.courriel,
            "numero": pr.numero,
            "type_notification": pr.type_notification,
            "priorite": pr.priorite,
        }
        for pr in proches
    ]


@app.post("/proches", status_code=201)
def creer_proche(payload: ProchePayload, db: Session = Depends(get_db)):
    personne = (
        db.query(PersonneSurveillee)
        .filter(PersonneSurveillee.id == payload.personne_surveillee_id)
        .first()
    )
    if not personne:
        raise HTTPException(status_code=404, detail="Personne surveillée introuvable")

    user = Utilisateur(
        nom=payload.nom,
        prenom=payload.prenom,
        role=RoleUtilisateur.PROCHE_AIDANT,
    )
    db.add(user)
    db.flush()

    proche = Proche(
        utilisateur_id=user.id,
        personne_surveillee_id=payload.personne_surveillee_id,
        courriel=payload.courriel,
        numero=payload.numero,
        type_notification=payload.type_notification,
        priorite=payload.priorite,
    )
    db.add(proche)
    db.commit()
    db.refresh(proche)

    return {
        "id": proche.id,
        "utilisateur_id": user.id,
        "personne_surveillee_id": proche.personne_surveillee_id,
        "nom": user.nom,
        "prenom": user.prenom,
        "courriel": proche.courriel,
        "numero": proche.numero,
        "type_notification": proche.type_notification,
        "priorite": proche.priorite,
    }


@app.put("/proches/{proche_id}")
def modifier_proche(
    proche_id: int,
    payload: ProchePayload,
    db: Session = Depends(get_db),
):
    proche = db.query(Proche).filter(Proche.id == proche_id).first()
    if not proche:
        raise HTTPException(status_code=404, detail="Proche introuvable")

    if proche.utilisateur:
        proche.utilisateur.nom = payload.nom
        proche.utilisateur.prenom = payload.prenom
    proche.personne_surveillee_id = payload.personne_surveillee_id
    proche.courriel = payload.courriel
    proche.numero = payload.numero
    proche.type_notification = payload.type_notification
    proche.priorite = payload.priorite

    db.commit()
    return {"status": "updated", "id": proche.id}


@app.delete("/proches/{proche_id}")
def supprimer_proche(proche_id: int, db: Session = Depends(get_db)):
    proche = db.query(Proche).filter(Proche.id == proche_id).first()
    if not proche:
        raise HTTPException(status_code=404, detail="Proche introuvable")

    user = proche.utilisateur
    db.delete(proche)
    if user:
        db.delete(user)
    db.commit()
    return {"status": "deleted", "id": proche_id}


@app.get("/alerts")
def lister_alertes(db: Session = Depends(get_db)):
    alertes = db.query(Alerte).order_by(Alerte.horodatage.desc()).all()
    return [
        {
            "id": a.id,
            "personne_surveillee_id": a.personne_surveillee_id,
            "personne": nom_complet(
                a.personne_surveillee.utilisateur if a.personne_surveillee else None
            )
            or f"Personne #{a.personne_surveillee_id}",
            "type_anomalie": a.type_anomalie,
            "severite": a.severite,
            "score_anomalie": a.score_anomalie,
            "debut": a.debut.isoformat() if a.debut else None,
            "duree_estimee": a.duree_estimee,
            "statut": a.statut,
            "message": a.message,
            "horodatage": a.horodatage.isoformat() if a.horodatage else None,
        }
        for a in alertes
    ]


# Point d'entrée utilisé par le moteur pour transmettre une prédiction.
@app.post("/alerts")
def creer_alerte(
    payload: AlerteCreationPayload,
    response: Response,
    db: Session = Depends(get_db),
):
    try:
        resultat = GestionnaireAlertes(
            db, sender=create_email_sender()
        ).creer_depuis_prediction(
            personne_surveillee_id=payload.personne_surveillee_id,
            type_anomalie=payload.type_anomalie,
            score_anomalie=payload.score_anomalie,
            debut=payload.debut,
            duree_estimee=payload.duree_estimee,
            severite=payload.severite,
        )
    except PersonneSurveilleeIntrouvable as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    alerte = resultat["alerte"]
    response.status_code = 200 if resultat["doublon"] else 201
    return {
        "id": alerte.id,
        "personne_surveillee_id": alerte.personne_surveillee_id,
        "type_anomalie": alerte.type_anomalie,
        "severite": alerte.severite,
        "score_anomalie": alerte.score_anomalie,
        "debut": alerte.debut.isoformat() if alerte.debut else None,
        "duree_estimee": alerte.duree_estimee,
        "statut": alerte.statut,
        "message": alerte.message,
        "horodatage": alerte.horodatage.isoformat() if alerte.horodatage else None,
        "doublon": resultat["doublon"],
        "notifications": resultat["notifications"],
    }


@app.post("/anomalies/inject")
def injecter_anomalie(
    payload: InjectionAnomaliePayload,
    response: Response,
    db: Session = Depends(get_db),
):
    personne_id = payload.personne_surveillee_id
    if personne_id is None:
        premiere_personne = db.query(PersonneSurveillee).order_by(PersonneSurveillee.id.asc()).first()
        if premiere_personne is None:
            raise HTTPException(
                status_code=404,
                detail="Aucune personne surveillée enregistrée pour recevoir l'anomalie injectée.",
            )
        personne_id = premiere_personne.id

    severite_defaut = ANOMALIE_SEVERITE[payload.anomaly_type]
    score = SCORE_INJECTION_PAR_SEVERITE.get(severite_defaut, 0.75)

    try:
        resultat = GestionnaireAlertes(
            db, sender=create_email_sender()
        ).creer_depuis_prediction(
            personne_surveillee_id=personne_id,
            type_anomalie=payload.anomaly_type,
            score_anomalie=score,
            debut=datetime.now(),
            duree_estimee=formater_duree_minutes(payload.duration),
        )
    except PersonneSurveilleeIntrouvable as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        simulateur.injecter_anomalie(
            type_anomalie=payload.anomaly_type,
            score=score,
            piece=payload.room,
        )
    except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Impossible d'afficher l'anomalie dans le simulateur : {exc}",
        ) from exc

    alerte = resultat["alerte"]
    response.status_code = 200 if resultat["doublon"] else 201
    return {
        "id": alerte.id,
        "personne_surveillee_id": alerte.personne_surveillee_id,
        "type_anomalie": alerte.type_anomalie,
        "severite": alerte.severite,
        "score_anomalie": alerte.score_anomalie,
        "debut": alerte.debut.isoformat() if alerte.debut else None,
        "duree_estimee": alerte.duree_estimee,
        "room": payload.room,
        "statut": alerte.statut,
        "message": alerte.message,
        "horodatage": alerte.horodatage.isoformat() if alerte.horodatage else None,
        "doublon": resultat["doublon"],
        "notifications": resultat["notifications"],
    }


@app.patch("/alerts/{alerte_id}")
def maj_statut_alerte(
    alerte_id: int,
    payload: AlerteStatutPayload,
    db: Session = Depends(get_db),
):
    alerte = db.query(Alerte).filter(Alerte.id == alerte_id).first()
    if not alerte:
        raise HTTPException(status_code=404, detail="Alerte introuvable")

    alerte.statut = payload.statut
    db.commit()
    return {"status": "updated", "id": alerte.id, "nouveau_statut": alerte.statut}


@app.get("/notifications")
def lister_notifications(db: Session = Depends(get_db)):
    notifs = db.query(Notification).order_by(Notification.horodatage.desc()).all()
    return [
        {
            "id": n.id,
            "alerte_id": n.alerte_id,
            "proche_id": n.proche_id,
            "canal": n.canal,
            "destinataire": n.destinataire,
            "proche_aidant": nom_complet(
                n.proche.utilisateur if n.proche else None
            )
            or n.destinataire,
            "statut": n.statut,
            "message": n.alerte.message if n.alerte else "",
            "horodatage": n.horodatage.isoformat() if n.horodatage else None,
        }
        for n in notifs
    ]


@app.post("/simulation/start")
def demarrer_simulation():
    try:
        return simulateur.demarrer()
    except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Simulation indisponible : {exc}",
        ) from exc


@app.post("/simulation/pause")
def mettre_en_pause_simulation():
    return simulateur.pause()


@app.post("/simulation/reset")
def reinitialiser_simulation():
    try:
        return simulateur.reinitialiser()
    except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Simulation indisponible : {exc}",
        ) from exc


@app.post("/simulation/speed")
def changer_vitesse_simulation(payload: SimulationSpeedPayload):
    return simulateur.changer_vitesse(payload.speed)


@app.get("/realtime/state")
def obtenir_etat_temps_reel():
    return simulateur.etat()


@app.get("/events")
def obtenir_evenements_temps_reel():
    return simulateur.evenements()


@app.put("/model/threshold")
def changer_seuil_modele(payload: ModelThresholdPayload):
    return simulateur.changer_seuil(payload.threshold)


@app.get("/model/metrics")
def obtenir_metriques_modele():
    return simulateur.metriques_modele()


@app.get("/model/scores-distribution")
def obtenir_distribution_scores():
    return simulateur.distribution_scores()
