import logging
import os
import smtplib
from email.message import EmailMessage

from DB import Notification


logger = logging.getLogger(__name__)


class NotificationDeliveryError(Exception):
    """Indique qu'une notification n'a pas pu être remise à son destinataire."""

class SMTPEmailSender:
    def __init__(self):
        """Charge les paramètres SMTP au moment de créer le transport."""
        self.host = os.getenv("VIGIEHOME_SMTP_HOST", "")
        self.port = os.getenv("VIGIEHOME_SMTP_PORT", "587")
        self.username = os.getenv("VIGIEHOME_SMTP_USERNAME", "")
        self.password = os.getenv("VIGIEHOME_SMTP_PASSWORD", "")
        self.sender = os.getenv("VIGIEHOME_SMTP_FROM", "")
        self.use_starttls = os.getenv("VIGIEHOME_SMTP_STARTTLS", "true").lower() in {
            "1",
            "true",
            "yes",
        }
        self.timeout = os.getenv("VIGIEHOME_SMTP_TIMEOUT", "10")

    def send(self, canal: str, destinataire: str, sujet: str, contenu: str) -> None:
        """Envoie un courriel SMTP; lève NotificationDeliveryError si l'envoi échoue."""
        # Un canal non pris en charge doit échouer clairement, jamais simuler un envoi.
        if canal != "courriel":
            raise NotificationDeliveryError(
                f"Le canal « {canal} » n'est pas configuré; seul le courriel est pris en charge."
            )
        if not self.host:
            raise NotificationDeliveryError(
                "Serveur SMTP non configuré (VIGIEHOME_SMTP_HOST)."
            )
        if not self.sender:
            raise NotificationDeliveryError(
                "Adresse d'expédition non configurée (VIGIEHOME_SMTP_FROM)."
            )
        if not destinataire:
            raise NotificationDeliveryError("Le destinataire n'a pas d'adresse courriel.")

        try:
            port = int(self.port)
            timeout = float(self.timeout)
        except ValueError as exc:
            raise NotificationDeliveryError(
                "VIGIEHOME_SMTP_PORT et VIGIEHOME_SMTP_TIMEOUT doivent être numériques."
            ) from exc

        try:
            message = EmailMessage()
            message["Subject"] = sujet
            message["From"] = self.sender
            message["To"] = destinataire
            message.set_content(contenu)
        except (TypeError, ValueError) as exc:
            raise NotificationDeliveryError(
                f"Adresse ou contenu du courriel invalide : {exc}"
            ) from exc

        try:
            with smtplib.SMTP(self.host, port, timeout=timeout) as serveur:
                # STARTTLS est activé par défaut; un SMTP local de test peut le désactiver.
                if self.use_starttls:
                    serveur.starttls()
                if self.username:
                    serveur.login(self.username, self.password)
                serveur.send_message(message)
        except (OSError, smtplib.SMTPException) as exc:
            raise NotificationDeliveryError(f"Échec de l'envoi SMTP : {exc}") from exc


class GestionnaireNotifications:
    def __init__(self, db_session, sender=None):
        """Associe une session SQL à un transport SMTP réel ou substituable en test."""
        self.session = db_session
        self.sender = sender or SMTPEmailSender()

    def notifier_proches(self, alerte, proches) -> list[dict]:
        """Enregistre puis envoie une notification à chaque proche de l'alerte.

        Retourne le statut de chaque tentative et son erreur éventuelle.
        """
        resultats = []
        sujet = f"VigieHome — Alerte {alerte.severite}"

        for proche in proches:
            canal = (proche.type_notification or "courriel").strip().lower()
            destinataire = proche.courriel if canal == "courriel" else (proche.numero or "")
            notification = Notification(
                alerte_id=alerte.id,
                proche_id=proche.id,
                canal=canal,
                destinataire=destinataire,
                statut="en_attente",
            )
            self.session.add(notification)
            # Enregistre la tentative avant le réseau pour la conserver en cas d'arrêt.
            self.session.commit()
            self.session.refresh(notification)

            # Le transport injectable permet de tester sans envoyer de vrai courriel.
            try:
                self.sender.send(
                    canal,
                    destinataire,
                    sujet,
                    alerte.message or "Une anomalie a été détectée.",
                )
            except NotificationDeliveryError as exc:
                notification.statut = "echec"
                logger.warning(
                    "Échec de notification %s pour le proche %s: %s",
                    notification.id,
                    proche.id,
                    exc,
                )
                resultat = {
                    "id": notification.id,
                    "proche_id": proche.id,
                    "canal": canal,
                    "destinataire": destinataire,
                    "statut": notification.statut,
                    "erreur": str(exc),
                }
            else:
                notification.statut = "envoyee"
                resultat = {
                    "id": notification.id,
                    "proche_id": proche.id,
                    "canal": canal,
                    "destinataire": destinataire,
                    "statut": notification.statut,
                }

            self.session.commit()
            resultats.append(resultat)

        return resultats
