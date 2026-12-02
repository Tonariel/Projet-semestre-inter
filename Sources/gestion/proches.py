import sys
from pathlib import Path

_sources_dir = str(Path(__file__).resolve().parent.parent)
if _sources_dir not in sys.path:
    sys.path.insert(0, _sources_dir)

from DB import session, Utilisateur, Proche, PersonneSurveillee, RoleUtilisateur


class GestionnaireProches:
    """Classe responsable de la gestion CRUD des proches aidants."""

    def __init__(self, db_session):
        self.session = db_session

    def _afficher_personnes_surveillees(self):
        personnes = self.session.query(PersonneSurveillee).all()
        if not personnes:
            print("Aucune personne surveillée enregistrée.")
            return []

        print("\n--- Personnes surveillées disponibles ---")
        for p in personnes:
            nom_complet = (
                f"{p.utilisateur.prenom} {p.utilisateur.nom}"
                if p.utilisateur
                else "Utilisateur inconnu"
            )
            print(f"ID: {p.id} | {nom_complet}")
        return personnes

    def creer(self):
        personnes = self._afficher_personnes_surveillees()
        if not personnes:
            print("Veuillez d'abord créer une personne surveillée.")
            return

        try:
            personne_id = int(input("ID de la personne surveillée à associer : "))
        except ValueError:
            print("Erreur : ID invalide.")
            return

        personne = (
            self.session.query(PersonneSurveillee)
            .filter(PersonneSurveillee.id == personne_id)
            .first()
        )
        if not personne:
            print("Erreur : personne surveillée introuvable.")
            return

        nom = input("Nom du proche : ").strip()
        prenom = input("Prénom du proche : ").strip()
        courriel = input("Courriel : ").strip()
        if not courriel:
            print("Erreur : le courriel est obligatoire.")
            return

        numero = input("Numéro de téléphone : ").strip()
        type_notif = input("Type de notification (courriel/sms) [courriel] : ").strip() or "courriel"

        priorite_txt = input("Priorité (1 = principal, 2 = secondaire...) [1] : ").strip()
        try:
            priorite = int(priorite_txt) if priorite_txt else 1
        except ValueError:
            print("Priorité invalide, valeur par défaut (1) appliquée.")
            priorite = 1

        utilisateur = Utilisateur(
            nom=nom,
            prenom=prenom,
            role=RoleUtilisateur.PROCHE_AIDANT,
        )
        self.session.add(utilisateur)
        self.session.flush()

        nouveau_proche = Proche(
            utilisateur_id=utilisateur.id,
            personne_surveillee_id=personne.id,
            courriel=courriel,
            numero=numero,
            type_notification=type_notif,
            priorite=priorite,
        )
        self.session.add(nouveau_proche)
        self.session.commit()
        print("Proche ajouté avec succès !")

    def afficher_tous(self):
        proches_db = self.session.query(Proche).order_by(Proche.priorite.asc()).all()

        if not proches_db:
            print("Aucun proche enregistré.")
            return

        print("\n--- Liste des proches ---")
        for proche in proches_db:
            nom_complet = (
                f"{proche.utilisateur.prenom} {proche.utilisateur.nom}"
                if proche.utilisateur
                else "Sans nom"
            )
            print(
                f"ID: {proche.id} | {nom_complet} | Personne #{proche.personne_surveillee_id} | "
                f"Courriel: {proche.courriel} | Tel: {proche.numero} | "
                f"Notif: {proche.type_notification} | Priorité: {proche.priorite}"
            )

    # Alias conservé pour éviter tout AttributeError si appelé sous le nom afficher()
    afficher = afficher_tous

    def modifier(self):
        self.afficher_tous()
        if self.session.query(Proche).count() == 0:
            return

        try:
            choix_id = int(input("\nEntrez l'ID du proche à modifier : "))
        except ValueError:
            print("Erreur : veuillez entrer un numéro valide.")
            return

        proche = self.session.query(Proche).filter(Proche.id == choix_id).first()
        if not proche:
            print("ID introuvable dans la base de données.")
            return

        print(f"\n--- Modification du proche #{proche.id} ---")
        print("(Appuyez sur Entrée sans rien écrire pour conserver la valeur actuelle)")

        if proche.utilisateur:
            nouveau_nom = input(f"Nom [{proche.utilisateur.nom}] : ").strip()
            if nouveau_nom:
                proche.utilisateur.nom = nouveau_nom

            nouveau_prenom = input(f"Prénom [{proche.utilisateur.prenom}] : ").strip()
            if nouveau_prenom:
                proche.utilisateur.prenom = nouveau_prenom

        nouveau_courriel = input(f"Courriel [{proche.courriel}] : ").strip()
        if nouveau_courriel:
            proche.courriel = nouveau_courriel

        nouveau_numero = input(f"Numéro [{proche.numero}] : ").strip()
        if nouveau_numero:
            proche.numero = nouveau_numero

        nouveau_type = input(f"Type notification [{proche.type_notification}] : ").strip()
        if nouveau_type:
            proche.type_notification = nouveau_type

        nouvelle_priorite = input(f"Priorité [{proche.priorite}] : ").strip()
        if nouvelle_priorite:
            try:
                proche.priorite = int(nouvelle_priorite)
            except ValueError:
                print("Priorité invalide ignorée. L'ancienne priorité est conservée.")

        self.session.commit()
        print("Proche modifié avec succès !")

    def supprimer(self):
        self.afficher_tous()
        if self.session.query(Proche).count() == 0:
            return

        try:
            choix_id = int(input("\nEntrez l'ID du proche à supprimer : "))
        except ValueError:
            print("Erreur : veuillez entrer un numéro valide.")
            return

        proche = self.session.query(Proche).filter(Proche.id == choix_id).first()
        if not proche:
            print("ID introuvable.")
            return

        utilisateur = proche.utilisateur
        self.session.delete(proche)
        if utilisateur:
            self.session.delete(utilisateur)
        self.session.commit()
        print("Proche supprimé avec succès !")


if __name__ == "__main__":
    gestionnaire = GestionnaireProches(session)

    while True:
        print("\n===== GESTION DES PROCHES =====")
        choix = input("1. Créer | 2. Afficher | 3. Modifier | 4. Supprimer | 5. Quitter : ")

        if choix == "1":
            gestionnaire.creer()
        elif choix == "2":
            gestionnaire.afficher_tous()
        elif choix == "3":
            gestionnaire.modifier()
        elif choix == "4":
            gestionnaire.supprimer()
        elif choix == "5":
            print("Au revoir !")
            break
