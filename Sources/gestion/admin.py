import sys
from pathlib import Path

_sources_dir = str(Path(__file__).resolve().parent.parent)
if _sources_dir not in sys.path:
    sys.path.insert(0, _sources_dir)

from DB import session, Utilisateur, Administrateur, RoleUtilisateur


class GestionnaireAdmin:
    def __init__(self, db_session):
        self.session = db_session

    def creer(self):
        nom = input("Nom : ").strip()
        prenom = input("Prénom : ").strip()
        courriel = input("Courriel : ").strip()

        if not courriel:
            print("Erreur : le courriel est obligatoire.")
            return

        existant = (
            self.session.query(Administrateur)
            .filter(Administrateur.courriel == courriel)
            .first()
        )
        if existant:
            print("Erreur : un administrateur utilise déjà ce courriel.")
            return

        nouvel_utilisateur = Utilisateur(
            nom=nom,
            prenom=prenom,
            role=RoleUtilisateur.ADMINISTRATEUR,
        )
        self.session.add(nouvel_utilisateur)
        self.session.flush()

        nouvel_admin = Administrateur(
            courriel=courriel,
            utilisateur_id=nouvel_utilisateur.id,
        )
        self.session.add(nouvel_admin)
        self.session.commit()
        print("Administrateur créé avec succès !")

    def afficher(self):
        admins = (
            self.session.query(Utilisateur)
            .filter(Utilisateur.role == RoleUtilisateur.ADMINISTRATEUR)
            .all()
        )
        if not admins:
            print("Aucun administrateur.")
            return

        print("\n--- Liste des administrateurs ---")
        for user in admins:
            detail = (
                self.session.query(Administrateur)
                .filter(Administrateur.utilisateur_id == user.id)
                .first()
            )
            courriel = detail.courriel if detail else "Non renseigné"
            print(f"ID: {user.id} | {user.prenom} {user.nom} | Courriel: {courriel}")

    def modifier(self):
        admins = (
            self.session.query(Utilisateur)
            .filter(Utilisateur.role == RoleUtilisateur.ADMINISTRATEUR)
            .all()
        )
        if not admins:
            print("Aucun administrateur.")
            return

        self.afficher()
        try:
            choix_id = int(input("\nEntrez l'ID de l'administrateur à modifier : "))
        except ValueError:
            print("Erreur : veuillez entrer un numéro valide.")
            return

        user = (
            self.session.query(Utilisateur)
            .filter(
                Utilisateur.id == choix_id,
                Utilisateur.role == RoleUtilisateur.ADMINISTRATEUR,
            )
            .first()
        )
        if not user:
            print("ID introuvable dans la base de données.")
            return

        detail = (
            self.session.query(Administrateur)
            .filter(Administrateur.utilisateur_id == user.id)
            .first()
        )
        courriel_actuel = detail.courriel if detail else ""

        print(f"\n--- Modification de l'administrateur #{user.id} ---")
        print("(Appuyez sur Entrée sans rien écrire pour conserver la valeur actuelle)")

        nouveau_nom = input(f"Nom [{user.nom}] : ").strip()
        if nouveau_nom:
            user.nom = nouveau_nom

        nouveau_prenom = input(f"Prénom [{user.prenom}] : ").strip()
        if nouveau_prenom:
            user.prenom = nouveau_prenom

        nouveau_courriel = input(f"Courriel [{courriel_actuel}] : ").strip()
        if nouveau_courriel and nouveau_courriel != courriel_actuel:
            doublon = (
                self.session.query(Administrateur)
                .filter(Administrateur.courriel == nouveau_courriel)
                .first()
            )
            if doublon:
                print("Erreur : ce courriel est déjà utilisé. Ancien courriel conservé.")
            elif detail:
                detail.courriel = nouveau_courriel
            else:
                self.session.add(
                    Administrateur(courriel=nouveau_courriel, utilisateur_id=user.id)
                )

        self.session.commit()
        print("Administrateur modifié avec succès !")

    def supprimer(self):
        admins = (
            self.session.query(Utilisateur)
            .filter(Utilisateur.role == RoleUtilisateur.ADMINISTRATEUR)
            .all()
        )
        if not admins:
            print("Aucun administrateur.")
            return

        self.afficher()
        try:
            choix_id = int(input("\nEntrez l'ID de l'administrateur à supprimer : "))
        except ValueError:
            print("Erreur : veuillez entrer un numéro valide.")
            return

        user = (
            self.session.query(Utilisateur)
            .filter(
                Utilisateur.id == choix_id,
                Utilisateur.role == RoleUtilisateur.ADMINISTRATEUR,
            )
            .first()
        )
        if not user:
            print("ID introuvable.")
            return

        detail = (
            self.session.query(Administrateur)
            .filter(Administrateur.utilisateur_id == user.id)
            .first()
        )
        if detail:
            self.session.delete(detail)
        self.session.delete(user)
        self.session.commit()
        print("Administrateur supprimé avec succès !")


if __name__ == "__main__":
    gestionnaire = GestionnaireAdmin(session)
    while True:
        print("\n===== GESTION DES ADMINISTRATEURS =====")
        choix = input("1. Créer | 2. Afficher | 3. Modifier | 4. Supprimer | 5. Quitter : ")
        if choix == "1":
            gestionnaire.creer()
        elif choix == "2":
            gestionnaire.afficher()
        elif choix == "3":
            gestionnaire.modifier()
        elif choix == "4":
            gestionnaire.supprimer()
        elif choix == "5":
            print("Au revoir !")
            break
