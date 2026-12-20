import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from DB import Alerte, PersonneSurveillee

CHEMIN_ARUBA = Path(__file__).resolve().parent.parent / "Data" / "aruba.txt"

ERREURS_SIMULEES = {
    # Ajoute une alerte moyenne quand aucune pièce Cuisine n'est dominante à midi.
    "routine_repas_absente": {
        "message": "Pas de pièce dominante Cuisine à midi.",
        "severite": "moyen",
        "duree_estimee": "N/A",
    },
    # Ajoute une alerte moyenne pour une activité nocturne excessive.
    "activite_nocturne": {
        "message": "Trop de capteurs actifs pendant la nuit.",
        "severite": "moyen",
        "duree_estimee": "N/A",
    },
    # Ajoute une alerte élevée pour quatre heures sans activité.
    "inactivite_prolongee": {
        "message": "Inactivité prolongée de 4 heures.",
        "severite": "eleve",
        "duree_estimee": "4 h",
    },
    # Ajoute une alerte élevée pour une sortie par la porte entre 1 h et 5 h.
    "sortie_inhabituelle": {
        "message": "Sortie inhabituelle par la porte entre 1 h et 5 h.",
        "severite": "eleve",
        "duree_estimee": "N/A",
    },
    # Ajoute une alerte faible lorsqu'une activité dépasse le niveau normal.
    "activite_excessive": {
        "message": "Activité excessive détectée.",
        "severite": "faible",
        "duree_estimee": "N/A",
    },
}

MAPPING_CAPTEURS_aruba = {
    # Chambre principale
    "M001": "Chambre",
    "M002": "Chambre",
    "M003": "Chambre",
    "M004": "Chambre",
    "M005": "Chambre",
    "M006": "Chambre",
    "M007": "Chambre",
    "M008": "Chambre",
    "M009": "Chambre",
    "M010": "Chambre",
    "M011": "Chambre",
    "M012": "Chambre",
    "ENTERHOME": "Chambre",
    "LEAVEHOME": "Chambre",
    # Salle de bain
    "M015": "Salle_de_bain",
    "M016": "Salle_de_bain",
    "M017": "Salle_de_bain",
    # Cuisine
    "M018": "Cuisine",
    "M019": "Cuisine",
    "M020": "Cuisine",
    "M051": "Cuisine",
    "M052": "Cuisine",
    # Salon / Salle à manger
    "M013": "Salon",
    "M014": "Salon",
    "M021": "Salon",
    "M022": "Salon",
    "M023": "Salon",
    "M024": "Salon",
    "M025": "Salon",
    "M026": "Salon",
    "M027": "Salon",
    "M028": "Salon",
    "M029": "Salon",
    # Couloirs et entrée
    "M030": "Couloir",
    "M031": "Couloir",
    # Portes
    "D001": "Porte_Entree",
    "D002": "Porte_Arriere",
    "D004": "Placard",
    # Température
    "T001": "Temperature",
    "T002": "Temperature",
    "T003": "Temperature",
    "T004": "Temperature",
    "T005": "Temperature",
}


class Donnee:
    def __init__(self, timestamp, capteur, valeur):
        self.timestamp = timestamp
        self.capteur = capteur
        self.valeur = valeur

    def afficher(self):
        print(self.timestamp, self.capteur, self.valeur)


def charger_donnees(chemin: Path = CHEMIN_ARUBA) -> pd.DataFrame:
    """
    Charge et nettoie le fichier CASAS Aruba dans un DataFrame indexé par timestamp.
    N'est plus exécuté automatiquement à l'importation du module.
    """
    enregistrements = []

    with open(chemin, "r", encoding="utf-8", errors="ignore") as fichier:
        for ligne in fichier:
            elements = ligne.split()
            if len(elements) < 4:
                continue

            timestamp = f"{elements[0]} {elements[1]}"
            capteur = elements[2]
            valeur = elements[3]
            enregistrements.append(
                {"timestamp": timestamp, "capteur": capteur, "valeur": valeur}
            )

    if not enregistrements:
        return pd.DataFrame(columns=["capteur", "valeur"])

    df = pd.DataFrame(enregistrements)
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        format="mixed",
        errors="coerce",
    )
    df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    return df


CAPTEURS_TEMPERATURE = frozenset({"T001", "T002", "T003", "T004", "T005"})


def est_capteur_temperature(capteur: object) -> bool:
    if not isinstance(capteur, str):
        return False
    return capteur in CAPTEURS_TEMPERATURE or capteur.startswith("T")


def salle_du_capteur(capteur: object) -> Optional[str]:
    if not isinstance(capteur, str) or est_capteur_temperature(capteur):
        return None
    salle = MAPPING_CAPTEURS_aruba.get(capteur)
    if salle == "Temperature":
        return None
    return salle


def construire_dataframe_fenetres(
    dataframe: pd.DataFrame,
    duree_frame: pd.Timedelta = pd.Timedelta(minutes=30),
) -> pd.DataFrame:
    """
    Agrège le flux brut CASAS Aruba en fenêtres temporelles continues compatibles
    avec execute_Baseline() dans Sources/ML.py.

    Colonnes retournées :
      - timestamp : datetime64 (début de la fenêtre)
      - niveau_activite : int (nombre d'activations hors température dans la fenêtre)
      - nb_capteurs_actifs : int (nombre de capteurs distincts hors température)
      - piece_dominante : str (nom de pièce du mapping Aruba, ou 'Inactif')
      - inactivite : float (durée cumulée sans activité en secondes)
      - duree_fenetre : float (durée de la fenêtre en secondes)
    """
    colonnes = [
        "timestamp",
        "niveau_activite",
        "nb_capteurs_actifs",
        "piece_dominante",
        "inactivite",
        "duree_fenetre",
    ]
    if not isinstance(dataframe.index, pd.DatetimeIndex):
        raise ValueError("Le DataFrame doit avoir un DatetimeIndex.")

    duree = pd.Timedelta(duree_frame)
    if duree <= pd.Timedelta(0):
        raise ValueError("La durée d'une fenêtre doit être positive.")

    if dataframe.empty:
        return pd.DataFrame(columns=colonnes)

    dataframe = dataframe.sort_index()
    debut = dataframe.index.min().normalize()
    fin_max = dataframe.index.max()
    premiere_fenetre = debut + ((dataframe.index.min() - debut) // duree) * duree
    derniere_fenetre = debut + ((fin_max - debut) // duree) * duree
    grille_fenetres = pd.date_range(start=premiere_fenetre, end=derniere_fenetre, freq=duree)

    # Calcul des intervalles d'activation pour déterminer la pièce dominante
    capteurs_actifs: dict[str, pd.Timestamp] = {}
    intervalles: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    evenements_par_fenetre: dict[pd.Timestamp, list[tuple[pd.Timestamp, str, str, Optional[str]]]] = {}

    for timestamp, capteur, valeur in dataframe[["capteur", "valeur"]].itertuples(
        index=True, name=None
    ):
        if not isinstance(capteur, str) or est_capteur_temperature(capteur):
            continue

        valeur_norm = str(valeur).strip().upper()
        salle = salle_du_capteur(capteur)
        debut_fenetre = debut + ((timestamp - debut) // duree) * duree
        evenements_par_fenetre.setdefault(debut_fenetre, []).append(
            (timestamp, capteur, valeur_norm, salle)
        )

        if valeur_norm.startswith(("ON", "OPEN")):
            capteurs_actifs.setdefault(capteur, timestamp)
        elif valeur_norm.startswith(("OFF", "CLOSE")):
            debut_capteur = capteurs_actifs.pop(capteur, debut_fenetre)
            if salle is not None and timestamp > debut_capteur:
                intervalles.append((debut_capteur, timestamp, salle))

    # Ferme les capteurs restés ouverts uniquement jusqu'à la fin de leur fenêtre
    # afin de ne pas masquer une inactivité prolongée dans les fenêtres suivantes.
    for capteur, debut_capteur in capteurs_actifs.items():
        salle = salle_du_capteur(capteur)
        if salle is not None:
            fin_fenetre_capteur = debut + ((debut_capteur - debut) // duree + 1) * duree
            if fin_fenetre_capteur > debut_capteur:
                intervalles.append((debut_capteur, fin_fenetre_capteur, salle))

    durees_fenetres: dict[pd.Timestamp, dict[str, pd.Timedelta]] = {}
    for debut_intervalle, fin_intervalle, salle in intervalles:
        debut_fenetre = debut + ((debut_intervalle - debut) // duree) * duree
        while debut_fenetre < fin_intervalle:
            fin_fenetre = debut_fenetre + duree
            debut_chevauchement = max(debut_intervalle, debut_fenetre)
            fin_chevauchement = min(fin_intervalle, fin_fenetre)
            if debut_chevauchement < fin_chevauchement:
                durees_par_salle = durees_fenetres.setdefault(debut_fenetre, {})
                durees_par_salle[salle] = (
                    durees_par_salle.get(salle, pd.Timedelta(0))
                    + (fin_chevauchement - debut_chevauchement)
                )
            debut_fenetre = fin_fenetre

    lignes = []
    duree_sec = duree.total_seconds()
    dernier_ts_activite = premiere_fenetre

    for debut_fenetre in grille_fenetres:
        fin_fenetre = debut_fenetre + duree
        evenements = evenements_par_fenetre.get(debut_fenetre, [])

        if not evenements:
            inactivite_sec = max(0.0, (fin_fenetre - dernier_ts_activite).total_seconds())
            lignes.append(
                {
                    "timestamp": debut_fenetre,
                    "niveau_activite": 0,
                    "nb_capteurs_actifs": 0,
                    "piece_dominante": "Inactif",
                    "inactivite": inactivite_sec,
                    "duree_fenetre": duree_sec,
                }
            )
            continue

        activations = [
            ev for ev in evenements if ev[2].startswith(("ON", "OPEN"))
        ]
        niveau_activite = len(activations) if activations else len(evenements)
        nb_capteurs_actifs = len({ev[1] for ev in evenements})
        dernier_ts_activite = evenements[-1][0]

        # Priorité à Porte_Entree en cas d'ouverture nocturne (1h-5h) pour
        # garantir la détection du scénario baseline sortie_inhabituelle.
        porte_entree_ouverte_nuit = (
            1 <= debut_fenetre.hour <= 5
            and any(
                ev[3] == "Porte_Entree" and ev[2].startswith("OPEN")
                for ev in evenements
            )
        )

        if porte_entree_ouverte_nuit:
            piece_dominante = "Porte_Entree"
        else:
            durees_par_salle = durees_fenetres.get(debut_fenetre, {})
            if durees_par_salle:
                piece_dominante = max(durees_par_salle, key=durees_par_salle.get)
            else:
                compteur_salles: dict[str, int] = {}
                for _, _, _, salle in evenements:
                    if salle is not None:
                        compteur_salles[salle] = compteur_salles.get(salle, 0) + 1
                piece_dominante = (
                    max(compteur_salles, key=compteur_salles.get)
                    if compteur_salles
                    else "Inactif"
                )

        lignes.append(
            {
                "timestamp": debut_fenetre,
                "niveau_activite": niveau_activite,
                "nb_capteurs_actifs": nb_capteurs_actifs,
                "piece_dominante": piece_dominante,
                "inactivite": 0.0,
                "duree_fenetre": duree_sec,
            }
        )

    return pd.DataFrame(lignes, columns=colonnes)


def informations_fenetres(
    dataframe: pd.DataFrame,
    duree_frame: pd.Timedelta,
) -> list[tuple[float, int, Optional[str], float]]:
    """
    Interface historique conservée pour compatibilité : retourne une liste de tuples
    (timestamp_unix, nb_capteurs_actifs, piece_dominante, duree_fenetre).
    """
    df_fenetres = construire_dataframe_fenetres(dataframe, duree_frame)
    if df_fenetres.empty:
        return []

    return [
        (
            row.timestamp.value / 1_000_000_000,
            int(row.nb_capteurs_actifs),
            None if row.piece_dominante == "Inactif" else row.piece_dominante,
            float(row.duree_fenetre),
        )
        for row in df_fenetres.itertuples(index=False)
    ]


# La fonction crée volontairement des fausses alertes. Elle ne vérifie pas les données réelles des capteurs ni les informations provenant de informations_fenetres
def erreur(
    session,
    personne_surveillee_id: int,
    nombre_erreurs: Optional[int] = None,
    debut: Optional[datetime] = None,
    fin: Optional[datetime] = None,
    rng: Optional[random.Random] = None,
) -> list[Alerte]:
    """Ajoute une ou plusieurs anomalies simulées à une personne surveillée."""
    # Vérifie que la personne surveillée existe avant de créer les alertes.
    personne = (
        session.query(PersonneSurveillee)
        .filter(PersonneSurveillee.id == personne_surveillee_id)
        .first()
    )
    if personne is None:
        raise ValueError(
            f"Personne surveillée #{personne_surveillee_id} introuvable."
        )

    # Utilise une graine fournie pour obtenir des résultats reproductibles.
    generateur = rng or random.Random()
    fin = fin or datetime.now()
    debut = debut or fin - timedelta(hours=24)
    if fin < debut:
        raise ValueError("La fin doit être postérieure au début.")

    # Si aucun nombre n'est donné, choisit une quantité au hasard.
    nombre_types = len(ERREURS_SIMULEES)
    if nombre_erreurs is None:
        nombre_erreurs = generateur.randint(1, nombre_types)
    if not isinstance(nombre_erreurs, int) or isinstance(nombre_erreurs, bool):
        raise TypeError("Le nombre d'erreurs doit être un entier.")
    if not 1 <= nombre_erreurs <= nombre_types:
        raise ValueError(
            f"Le nombre d'erreurs doit être compris entre 1 et {nombre_types}."
        )

    # Sélectionne des types différents sans répétition.
    types_selectionnes = generateur.sample(
        list(ERREURS_SIMULEES), nombre_erreurs
    )
    duree = fin - debut
    alertes = []

    # Place chaque alerte à un moment aléatoire dans l'intervalle.
    for type_anomalie in types_selectionnes:
        # Récupère les informations propres à cette alerte sélectionnée.
        details = ERREURS_SIMULEES[type_anomalie]
        decalage = generateur.randint(0, int(duree.total_seconds()))
        horodatage = debut + timedelta(seconds=decalage)
        # Construit une ligne Alerte avec les champs attendus par DB.py.
        alerte = Alerte(
            personne_surveillee_id=personne_surveillee_id,
            type_anomalie=type_anomalie,
            severite=details["severite"],
            score_anomalie=generateur.uniform(0.0, 1.0),
            debut=horodatage,
            duree_estimee=details["duree_estimee"],
            statut="active",
            message=details["message"],
            horodatage=horodatage,
        )
        # Ajoute cette nouvelle ligne à la session SQLAlchemy.
        session.add(alerte)
        alertes.append(alerte)

    # Enregistre toutes les alertes dans la base en une seule opération.
    session.commit()
    return alertes


if __name__ == "__main__":
    df = charger_donnees()
    duree = pd.Timedelta(minutes=30)
    resultats_fenetres = informations_fenetres(df, duree)

    print(
        "Timestamp Unix (s) | Nombre de capteurs différents | "
        "Pièce dominante | Durée de la fenêtre (secondes)"
    )
    for timestamp, nombre_capteurs, salle_dominante, duree_fenetre in resultats_fenetres[:20]:
        salle_affichee = "Indéterminée" if salle_dominante is None else salle_dominante
        print(f"{timestamp} | {nombre_capteurs} | {salle_affichee} | {duree_fenetre}")