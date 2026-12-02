from typing import Optional
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

from DB import (
    get_db,
    RoleUtilisateur,
    Utilisateur,
    PersonneSurveillee,
    Proche,
    Alerte,
    Notification,
)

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


class ProchePayload(BaseModel):
    nom: str
    prenom: str
    personne_surveillee_id: int
    courriel: str
    numero: Optional[str] = ""
    type_notification: Optional[str] = "courriel"
    priorite: Optional[int] = 1


class AlerteStatutPayload(BaseModel):
    statut: str  # "acquittee" ou "faux_positif"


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

    personne = PersonneSurveillee(utilisateur_id=user.id)
    db.add(personne)
    db.commit()
    db.refresh(personne)

    return {
        "id": personne.id,
        "utilisateur_id": user.id,
        "nom": user.nom,
        "prenom": user.prenom,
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
    db.commit()

    return {"id": personne.id, "nom": payload.nom, "prenom": payload.prenom}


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
            "statut": n.statut,
            "horodatage": n.horodatage.isoformat() if n.horodatage else None,
        }
        for n in notifs
    ]
