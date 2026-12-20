from datetime import datetime
from typing import Optional

from DB import Alerte, PersonneSurveillee
from gestion.notifications import GestionnaireNotifications


SEVERITES = {"faible", "moyen", "eleve"}

# Les règles par défaut peuvent être remplacées par une sévérité explicite.
ANOMALIE_SEVERITE = {
    "inactivite_prolongee": "eleve",
    "sortie_inhabituelle": "eleve",
    "routine_repas_absente": "moyen",
    "activite_nocturne": "moyen",
    "sejour_inhabituel": "moyen",
    "activite_excessive": "faible",
}

ANOMALIE_LIBELLES = {
    "inactivite_prolongee": "inactivité prolongée",
    "sejour_inhabituel": "séjour inhabituel dans une pièce",
    "activite_nocturne": "activité nocturne",
    "sortie_inhabituelle": "sortie inhabituelle",
    "routine_repas_absente": "routine de repas absente",
    "activite_excessive": "activité excessive",
}


class PersonneSurveilleeIntrouvable(LookupError):
    """Signale que l'identifiant reçu ne correspond à aucune personne surveillée."""

    pass


class GestionnaireAlertes:
    """Enregistre les alertes et notifie les proches associés."""

    def __init__(self, db_session, sender=None):
        """Prépare le gestionnaire avec la session de base et le transport courriel."""
        self.session = db_session
        self.notifications = GestionnaireNotifications(db_session, sender=sender)

    def creer_depuis_prediction(
        self,
        personne_surveillee_id: int,
        type_anomalie: str,
        score_anomalie: float = 0.0,
        debut: Optional[datetime] = None,
        duree_estimee: Optional[str] = None,
        severite: Optional[str] = None,
    ) -> dict:
        """Crée une alerte pour une prédiction et contacte les proches lié
        Ignore une alerte identique encore active pour éviter les notifications répétées
        Retourne l'alerte créée ou existante, l'indicateur de doublon et les livraisons
        """
        personne = (
            self.session.query(PersonneSurveillee)
            .filter(PersonneSurveillee.id == personne_surveillee_id)
            .first()
        )
        if personne is None:
            raise PersonneSurveilleeIntrouvable(
                f"Personne surveillée #{personne_surveillee_id} introuvable."
            )

        # Une sévérité fournie remplace la valeur par défaut propre à l'anomalie.
        niveau = (severite or ANOMALIE_SEVERITE.get(type_anomalie, "moyen")).lower()
        if niveau not in SEVERITES:
            raise ValueError(
                "La sévérité doit être 'faible', 'moyen' ou 'eleve'."
            )

        # Une alerte active du même type ne doit pas notifier deux fois le proche.
        alerte_existante = (
            self.session.query(Alerte)
            .filter(
                Alerte.personne_surveillee_id == personne_surveillee_id,
                Alerte.type_anomalie == type_anomalie,
                Alerte.statut == "active",
            )
            .order_by(Alerte.horodatage.desc())
            .first()
        )
        if alerte_existante is not None:
            return {
                "alerte": alerte_existante,
                "doublon": True,
                "notifications": [],
            }

        nom_personne = " ".join(
            part
            for part in (
                personne.utilisateur.prenom if personne.utilisateur else "",
                personne.utilisateur.nom if personne.utilisateur else "",
            )
            if part
        ) or f"personne #{personne.id}"
        libelle = ANOMALIE_LIBELLES.get(
            type_anomalie, type_anomalie.replace("_", " ")
        )
        # Le même message est conservé dans l'historique et envoyé par courriel.
        message = (
            f"VigieHome a détecté l'anomalie « {libelle} » pour {nom_personne}. "
            f"Sévérité : {niveau}."
        )
        if duree_estimee:
            message += f" Durée estimée : {duree_estimee}."

        alerte = Alerte(
            personne_surveillee_id=personne_surveillee_id,
            type_anomalie=type_anomalie,
            severite=niveau,
            score_anomalie=score_anomalie,
            debut=debut or datetime.now(),
            duree_estimee=duree_estimee or "N/A",
            statut="active",
            message=message,
        )
        self.session.add(alerte)
        # L'alerte est sauvegardée avant SMTP pour survivre à un échec d'envoi.
        self.session.commit()
        self.session.refresh(alerte)

        proches = sorted(personne.proches, key=lambda proche: proche.priorite or 1)
        resultats_notifications = self.notifications.notifier_proches(alerte, proches)
        return {
            "alerte": alerte,
            "doublon": False,
            "notifications": resultats_notifications,
        }
