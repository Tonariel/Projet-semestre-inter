import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from DB import Alerte, PersonneSurveillee

CHEMIN_ARUBA = Path(__file__).resolve().parent.parent / "Data" / "aruba.txt"

ERREURS_SIMULEES = {
    # Aucun passage en Cuisine depuis > 8 h (vérifié entre 11 h et 21 h).
    "routine_repas_absente": {
        "libelle": "routine de repas absente",
        "message": "Aucun passage en cuisine détecté depuis plus de 8 heures.",
        "severite": "moyen",
        "duree_estimee": "8 h 30",
        "duree_minutes_plage": (510, 600),
        "heures_valides": (11, 21),
        "score_plage": (0.70, 0.90),
    },
    # Activité élevée (niveau_activite > 10) entre 2 h et 5 h.
    "activite_nocturne": {
        "libelle": "activité nocturne",
        "message": "Activité nocturne inhabituelle détectée entre 2 h et 5 h.",
        "severite": "moyen",
        "duree_estimee": "1 h",
        "duree_minutes_plage": (30, 120),
        "heures_valides": (2, 6),
        "score_plage": (0.70, 0.92),
    },
    # Inactivité > 4 h en journée (entre 8 h et 21 h).
    "inactivite_prolongee": {
        "libelle": "inactivité prolongée",
        "message": "Inactivité prolongée de plus de 4 heures en journée.",
        "severite": "eleve",
        "duree_estimee": "4 h 30",
        "duree_minutes_plage": (270, 390),
        "heures_valides": (8, 21),
        "score_plage": (0.85, 1.00),
    },
    # Passage par la porte d'entrée (D001) entre 1 h et 5 h.
    "sortie_inhabituelle": {
        "libelle": "sortie inhabituelle",
        "message": "Sortie inhabituelle par la porte d'entrée entre 1 h et 5 h.",
        "severite": "eleve",
        "duree_estimee": "15 min",
        "duree_minutes_plage": (5, 30),
        "heures_valides": (1, 6),
        "score_plage": (0.85, 0.98),
    },
    # Activité dépassant Q3 + 1.5 * IQR dans une pièce active.
    "activite_excessive": {
        "libelle": "activité excessive",
        "message": "Activité excessive détectée par rapport aux habitudes de la pièce.",
        "severite": "faible",
        "duree_estimee": "30 min",
        "duree_minutes_plage": (30, 90),
        "heures_valides": (8, 21),
        "score_plage": (0.60, 0.80),
    },
}

CAPTEURS_CUISINE = frozenset({"M018", "M019", "M020", "M051", "M052"})
CAPTEURS_PAR_PIECE = {
    "Chambre": ("M001", "M002", "M003", "M004"),
    "Salle_de_bain": ("M015", "M016", "M017"),
    "Cuisine": ("M018", "M019", "M020"),
    "Salon": ("M021", "M022", "M023", "M024"),
    "Couloir": ("M030", "M031"),
    "Porte_Entree": ("D001",),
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


def _formater_duree_minutes(minutes: int) -> str:
    total = max(1, int(minutes))
    heures, reste = divmod(total, 60)
    if heures and reste:
        return f"{heures} h {reste:02d}"
    if heures:
        return f"{heures} h"
    return f"{reste} min"


def _tirer_horodatage_dans_plage(
    debut: datetime,
    fin: datetime,
    heures_valides: tuple[int, int],
    generateur: random.Random,
) -> datetime:
    """
    Tire un horodatage dans [debut, fin] respectant la plage horaire du scénario
    (heures_valides = (heure_debut, heure_fin_exclusive)) lorsque cet intervalle
    recoupe la plage demandée. Sinon, tire uniformément dans [debut, fin].
    """
    h_debut, h_fin = heures_valides
    plages: list[tuple[datetime, datetime]] = []

    jour_courant = debut.replace(hour=0, minute=0, second=0, microsecond=0)
    dernier_jour = fin.replace(hour=0, minute=0, second=0, microsecond=0)
    while jour_courant <= dernier_jour:
        plage_debut = jour_courant + timedelta(hours=h_debut)
        # h_fin est exclusif : on s'arrête à la dernière seconde de (h_fin - 1)
        plage_fin = jour_courant + timedelta(hours=h_fin) - timedelta(seconds=1)
        debut_effectif = max(debut, plage_debut)
        fin_effective = min(fin, plage_fin)
        if debut_effectif <= fin_effective:
            plages.append((debut_effectif, fin_effective))
        jour_courant += timedelta(days=1)

    if plages:
        p_debut, p_fin = generateur.choice(plages)
        decalage = generateur.randint(0, int((p_fin - p_debut).total_seconds()))
        return p_debut + timedelta(seconds=decalage)

    decalage = generateur.randint(0, int((fin - debut).total_seconds()))
    return debut + timedelta(seconds=decalage)


def erreur(
    session,
    personne_surveillee_id: int,
    nombre_erreurs: Optional[int] = None,
    debut: Optional[datetime] = None,
    fin: Optional[datetime] = None,
    rng: Optional[random.Random] = None,
    types_anomalies: Optional[list[str]] = None,
    ignorer_doublons: bool = True,
    notifier: bool = False,
    sender=None,
) -> list[Alerte]:
    """
    Génère et enregistre en base des alertes simulées cohérentes avec les
    5 scénarios de la baseline (plages horaires, scores, durées et sévérités).

    - Si `types_anomalies` est fourni, génère exactement ces scénarios.
    - Si `ignorer_doublons=True` (défaut), n'ajoute pas de doublon lorsqu'une
      alerte active du même type existe déjà pour la personne.
    - Si `notifier=True` (ou `sender` fourni), notifie les proches associés.
    """
    personne = (
        session.query(PersonneSurveillee)
        .filter(PersonneSurveillee.id == personne_surveillee_id)
        .first()
    )
    if personne is None:
        raise ValueError(
            f"Personne surveillée #{personne_surveillee_id} introuvable."
        )

    generateur = rng or random.Random()
    fin = fin or datetime.now()
    debut = debut or fin - timedelta(hours=24)
    if fin < debut:
        raise ValueError("La fin doit être postérieure au début.")

    types_actifs = {
        a.type_anomalie
        for a in session.query(Alerte)
        .filter(
            Alerte.personne_surveillee_id == personne_surveillee_id,
            Alerte.statut == "active",
        )
        .all()
    }

    if types_anomalies is not None:
        invalides = [t for t in types_anomalies if t not in ERREURS_SIMULEES]
        if invalides:
            autorises = ", ".join(sorted(ERREURS_SIMULEES))
            raise ValueError(
                f"Scénario(s) non pris en charge : {', '.join(invalides)}. "
                f"Scénarios retenus (baseline) : {autorises}."
            )
        # Supprime les doublons éventuels dans la demande en conservant l'ordre
        types_selectionnes = list(dict.fromkeys(types_anomalies))
        if ignorer_doublons:
            types_selectionnes = [
                t for t in types_selectionnes if t not in types_actifs
            ]
    else:
        candidats = (
            [t for t in ERREURS_SIMULEES if t not in types_actifs]
            if ignorer_doublons
            else list(ERREURS_SIMULEES)
        )
        if not candidats:
            return []

        nombre_types = len(candidats)
        if nombre_erreurs is None:
            nombre_erreurs = generateur.randint(1, nombre_types)
        if not isinstance(nombre_erreurs, int) or isinstance(nombre_erreurs, bool):
            raise TypeError("Le nombre d'erreurs doit être un entier.")
        if not 1 <= nombre_erreurs <= len(ERREURS_SIMULEES):
            raise ValueError(
                f"Le nombre d'erreurs doit être compris entre 1 et {len(ERREURS_SIMULEES)}."
            )
        nombre_effectif = min(nombre_erreurs, nombre_types)
        types_selectionnes = generateur.sample(candidats, nombre_effectif)

    nom_personne = (
        " ".join(
            part
            for part in (
                personne.utilisateur.prenom if personne.utilisateur else "",
                personne.utilisateur.nom if personne.utilisateur else "",
            )
            if part
        )
        or f"personne #{personne.id}"
    )

    alertes = []
    for type_anomalie in types_selectionnes:
        details = ERREURS_SIMULEES[type_anomalie]
        horodatage = _tirer_horodatage_dans_plage(
            debut, fin, details["heures_valides"], generateur
        )
        score_min, score_max = details["score_plage"]
        score = round(generateur.uniform(score_min, score_max), 3)
        duree_min, duree_max = details["duree_minutes_plage"]
        duree_estimee = _formater_duree_minutes(
            generateur.randint(duree_min, duree_max)
        )
        message = (
            f"VigieHome a détecté l'anomalie « {details['libelle']} » pour {nom_personne}. "
            f"Début : {horodatage.strftime('%H h %M')}. "
            f"Sévérité : {details['severite']}. "
            f"Durée estimée : {duree_estimee}."
        )

        alerte = Alerte(
            personne_surveillee_id=personne_surveillee_id,
            type_anomalie=type_anomalie,
            severite=details["severite"],
            score_anomalie=score,
            debut=horodatage,
            duree_estimee=duree_estimee,
            statut="active",
            message=message,
            horodatage=horodatage,
        )
        session.add(alerte)
        alertes.append(alerte)

    session.commit()
    for alerte in alertes:
        session.refresh(alerte)

    if (notifier or sender is not None) and alertes:
        from gestion.notifications import GestionnaireNotifications

        gestionnaire_notifs = GestionnaireNotifications(session, sender=sender)
        proches = sorted(personne.proches, key=lambda proche: proche.priorite or 1)
        for alerte in alertes:
            gestionnaire_notifs.notifier_proches(alerte, proches)

    return alertes


def _valider_scenarios(
    scenarios: Optional[list[str]],
    nombre_anomalies: Optional[int],
    generateur: random.Random,
) -> list[str]:
    if scenarios is not None:
        invalides = [s for s in scenarios if s not in ERREURS_SIMULEES]
        if invalides:
            autorises = ", ".join(sorted(ERREURS_SIMULEES))
            raise ValueError(
                f"Scénario(s) inconnu(s) : {', '.join(invalides)}. "
                f"Scénarios retenus (baseline) : {autorises}."
            )
        return list(dict.fromkeys(scenarios))

    tous = list(ERREURS_SIMULEES.keys())
    if nombre_anomalies is None:
        return tous
    if not isinstance(nombre_anomalies, int) or isinstance(nombre_anomalies, bool):
        raise TypeError("Le nombre d'anomalies doit être un entier.")
    if not 1 <= nombre_anomalies <= len(tous):
        raise ValueError(
            f"Le nombre d'anomalies doit être compris entre 1 et {len(tous)}."
        )
    return generateur.sample(tous, nombre_anomalies)


def injecter_anomalies_fenetres(
    df_fenetres: pd.DataFrame,
    scenarios: Optional[list[str]] = None,
    nombre_anomalies: Optional[int] = None,
    seuil_inactivite_heures: float = 4,
    seuil_sans_repas_heures: float = 8,
    rng: Optional[random.Random] = None,
) -> pd.DataFrame:
    """
    Injecte des anomalies synthétiques correspondant aux 5 scénarios de la baseline
    directement dans un DataFrame fenêtré (issu de construire_dataframe_fenetres).

    Ajoute les colonnes de vérité terrain `anomalie_reelle` (0/1) et
    `type_anomalie_reelle` afin d'évaluer la baseline et les modèles ML
    (`evaluer_modele`, `executer_modele_ocsvm`, `executer_modele_if`).
    """
    colonnes_requises = ("timestamp", "niveau_activite", "piece_dominante", "inactivite")
    manquantes = [c for c in colonnes_requises if c not in df_fenetres.columns]
    if manquantes:
        raise ValueError(
            "Colonnes manquantes pour injecter_anomalies_fenetres : "
            + ", ".join(manquantes)
        )

    df_out = df_fenetres.copy()
    if df_out.empty:
        df_out["anomalie_reelle"] = pd.Series(dtype="int64")
        df_out["type_anomalie_reelle"] = pd.Series(dtype="object")
        return df_out

    df_out["timestamp"] = pd.to_datetime(df_out["timestamp"])
    df_out = df_out.sort_values("timestamp").reset_index(drop=True)
    df_out["anomalie_reelle"] = 0
    df_out["type_anomalie_reelle"] = None

    generateur = rng or random.Random()
    scenarios_choisis = _valider_scenarios(scenarios, nombre_anomalies, generateur)

    if "duree_fenetre" in df_out.columns and not df_out["duree_fenetre"].dropna().empty:
        duree_sec = float(df_out["duree_fenetre"].dropna().iloc[0])
    elif len(df_out) >= 2:
        diff = (df_out["timestamp"].iloc[1] - df_out["timestamp"].iloc[0]).total_seconds()
        duree_sec = diff if diff > 0 else 1800.0
    else:
        duree_sec = 1800.0

    # Priorité d'étiquetage alignée sur execute_Baseline()
    priorite = {
        "activite_excessive": 1,
        "routine_repas_absente": 2,
        "activite_nocturne": 3,
        "sortie_inhabituelle": 4,
        "inactivite_prolongee": 5,
    }

    def marquer(indices, type_anomalie: str) -> None:
        for idx in indices:
            actuel = df_out.at[idx, "type_anomalie_reelle"]
            if actuel is None or priorite[type_anomalie] >= priorite[actuel]:
                df_out.at[idx, "anomalie_reelle"] = 1
                df_out.at[idx, "type_anomalie_reelle"] = type_anomalie

    heures = df_out["timestamp"].dt.hour
    jours = list(df_out["timestamp"].dt.normalize().unique())
    indices_occupes: set[int] = set()

    # 1. Sortie inhabituelle (Porte_Entree entre 1 h et 5 h)
    if "sortie_inhabituelle" in scenarios_choisis:
        candidats = df_out.index[(heures >= 1) & (heures <= 5)].tolist()
        if candidats:
            idx = generateur.choice(candidats)
            df_out.at[idx, "piece_dominante"] = "Porte_Entree"
            df_out.at[idx, "niveau_activite"] = generateur.randint(1, 3)
            if "nb_capteurs_actifs" in df_out.columns:
                df_out.at[idx, "nb_capteurs_actifs"] = 1
            df_out.at[idx, "inactivite"] = 0.0
            marquer([idx], "sortie_inhabituelle")
            indices_occupes.add(idx)

    # 2. Activité nocturne (niveau_activite > 10 entre 2 h et 5 h)
    if "activite_nocturne" in scenarios_choisis:
        candidats = [
            idx
            for idx in df_out.index[(heures >= 2) & (heures <= 5)].tolist()
            if idx not in indices_occupes
        ]
        if candidats:
            idx = generateur.choice(candidats)
            df_out.at[idx, "piece_dominante"] = generateur.choice(
                ["Chambre", "Salon", "Couloir", "Salle_de_bain"]
            )
            df_out.at[idx, "niveau_activite"] = generateur.randint(15, 28)
            if "nb_capteurs_actifs" in df_out.columns:
                df_out.at[idx, "nb_capteurs_actifs"] = generateur.randint(2, 5)
            df_out.at[idx, "inactivite"] = 0.0
            marquer([idx], "activite_nocturne")
            indices_occupes.add(idx)

    # 3. Routine de repas absente (aucun passage en Cuisine > 8 h entre 11 h et 21 h)
    jour_sans_repas = None
    if "routine_repas_absente" in scenarios_choisis:
        seuil_repas_sec = seuil_sans_repas_heures * 3600
        jours_candidats = []
        for jour in jours:
            mask_jour = df_out["timestamp"].dt.normalize() == jour
            heures_jour = df_out.loc[mask_jour, "timestamp"].dt.hour
            if ((heures_jour >= 11) & (heures_jour < 21)).any():
                jours_candidats.append(jour)

        if jours_candidats:
            jour_sans_repas = generateur.choice(jours_candidats)
            mask_plage = (
                (df_out["timestamp"].dt.normalize() == jour_sans_repas)
                & (heures >= 8)
                & (heures < 21)
            )
            idx_plage = df_out.index[mask_plage].tolist()
            if idx_plage:
                # Place un passage Cuisine au tout début (8h), puis supprime la Cuisine
                # sur le reste de la journée en maintenant une activité normale dans le Salon.
                idx_depart = idx_plage[0]
                ts_depart = df_out.at[idx_depart, "timestamp"]
                df_out.at[idx_depart, "piece_dominante"] = "Cuisine"
                df_out.at[idx_depart, "niveau_activite"] = max(
                    1, int(df_out.at[idx_depart, "niveau_activite"])
                )
                df_out.at[idx_depart, "inactivite"] = 0.0

                indices_anomalie_repas = []
                for idx in idx_plage[1:]:
                    if df_out.at[idx, "piece_dominante"] == "Cuisine":
                        df_out.at[idx, "piece_dominante"] = "Salon"
                    if df_out.at[idx, "piece_dominante"] == "Inactif":
                        df_out.at[idx, "piece_dominante"] = "Salon"
                        df_out.at[idx, "niveau_activite"] = generateur.randint(2, 4)
                        if "nb_capteurs_actifs" in df_out.columns:
                            df_out.at[idx, "nb_capteurs_actifs"] = 1
                        df_out.at[idx, "inactivite"] = 0.0
                    ecart = (df_out.at[idx, "timestamp"] - ts_depart).total_seconds()
                    if df_out.at[idx, "timestamp"].hour >= 11 and ecart > seuil_repas_sec:
                        indices_anomalie_repas.append(idx)
                        indices_occupes.add(idx)

                marquer(indices_anomalie_repas, "routine_repas_absente")

    # 4. Inactivité prolongée (> 4 h en journée, entre 8 h et 21 h)
    if "inactivite_prolongee" in scenarios_choisis:
        seuil_inact_sec = seuil_inactivite_heures * 3600
        nb_fenetres_bloc = int(seuil_inact_sec // duree_sec) + 2

        # Privilégie un autre jour que celui de routine_repas_absente si disponible
        jours_pref = [j for j in jours if j != jour_sans_repas] or jours
        blocs_valides: list[list[int]] = []
        for jour in jours_pref:
            idx_jour = [
                idx
                for idx in df_out.index[
                    (df_out["timestamp"].dt.normalize() == jour)
                    & (heures >= 8)
                    & (heures < 21)
                ].tolist()
                if idx not in indices_occupes
            ]
            for pos in range(0, len(idx_jour) - nb_fenetres_bloc + 1):
                bloc = idx_jour[pos : pos + nb_fenetres_bloc]
                # Vérifie la contiguïté temporelle du bloc
                if all(
                    (df_out.at[bloc[k + 1], "timestamp"] - df_out.at[bloc[k], "timestamp"]).total_seconds()
                    == duree_sec
                    for k in range(len(bloc) - 1)
                ):
                    blocs_valides.append(bloc)

        if blocs_valides:
            # Privilégie un bloc ne supprimant pas un passage Cuisine (évite un effet de bord sur routine_repas_absente)
            blocs_sans_cuisine = [
                bloc
                for bloc in blocs_valides
                if not (df_out.loc[bloc, "piece_dominante"] == "Cuisine").any()
            ]
            bloc_choisi = generateur.choice(blocs_sans_cuisine or blocs_valides)
            indices_anomalie_inact = []
            for rang, idx in enumerate(bloc_choisi, start=1):
                inact_val = rang * duree_sec
                df_out.at[idx, "piece_dominante"] = "Inactif"
                df_out.at[idx, "niveau_activite"] = 0
                if "nb_capteurs_actifs" in df_out.columns:
                    df_out.at[idx, "nb_capteurs_actifs"] = 0
                df_out.at[idx, "inactivite"] = inact_val
                indices_occupes.add(idx)
                if inact_val > seuil_inact_sec:
                    indices_anomalie_inact.append(idx)
            marquer(indices_anomalie_inact, "inactivite_prolongee")

    # 5. Activité excessive (règle IQR par pièce, hors Inactif et Porte_Entree)
    if "activite_excessive" in scenarios_choisis:
        pieces_candidates = [
            p
            for p in df_out["piece_dominante"].dropna().unique()
            if p not in {"Inactif", "Porte_Entree"}
        ]
        # Évite le jour où routine_repas_absente est injectée (sinon elle masque activite_excessive)
        jours_excessive = [j for j in jours if j != jour_sans_repas] or jours
        meilleure_piece = None
        meilleurs_candidats: list[int] = []
        for piece in pieces_candidates:
            idx_piece = [
                idx
                for idx in df_out.index[
                    (df_out["piece_dominante"] == piece)
                    & (df_out["timestamp"].dt.normalize().isin(jours_excessive))
                    & (heures >= 8)
                    & (heures < 21)
                ].tolist()
                if idx not in indices_occupes
            ]
            if len(idx_piece) > len(meilleurs_candidats):
                meilleurs_candidats = idx_piece
                meilleure_piece = piece

        if meilleure_piece is not None and meilleurs_candidats:
            donnees_piece = df_out.loc[
                df_out["piece_dominante"] == meilleure_piece, "niveau_activite"
            ]
            Q1 = float(donnees_piece.quantile(0.25))
            Q3 = float(donnees_piece.quantile(0.75))
            IQR = Q3 - Q1
            limite_haute = Q3 + 1.5 * IQR
            pic = max(int(limite_haute * 2) + 15, 35)

            # Privilégie un créneau matinal (< 11h) si le même jour subit routine_repas_absente
            candidats_sans_conflit = (
                [idx for idx in meilleurs_candidats if df_out.at[idx, "timestamp"].hour < 11]
                if jour_sans_repas is not None and len(jours) == 1
                else meilleurs_candidats
            )
            idx = generateur.choice(candidats_sans_conflit or meilleurs_candidats)
            df_out.at[idx, "niveau_activite"] = pic
            if "nb_capteurs_actifs" in df_out.columns:
                df_out.at[idx, "nb_capteurs_actifs"] = max(
                    3, int(df_out.at[idx, "nb_capteurs_actifs"])
                )
            df_out.at[idx, "inactivite"] = 0.0
            marquer([idx], "activite_excessive")
            indices_occupes.add(idx)

    return df_out


def generer_anomalies_capteurs(
    df_brut: pd.DataFrame,
    scenarios: Optional[list[str]] = None,
    nombre_anomalies: Optional[int] = None,
    jour_reference: Optional[pd.Timestamp] = None,
    seuil_inactivite_heures: float = 4,
    seuil_sans_repas_heures: float = 8,
    rng: Optional[random.Random] = None,
) -> pd.DataFrame:
    """
    Injecte les 5 scénarios d'anomalies de la baseline directement dans un
    DataFrame brut d'événements capteurs CASAS Aruba (DatetimeIndex, colonnes
    `capteur` et `valeur`), prêt à passer dans construire_dataframe_fenetres()
    puis execute_Baseline().
    """
    if not isinstance(df_brut.index, pd.DatetimeIndex):
        raise ValueError("Le DataFrame brut doit avoir un DatetimeIndex.")

    generateur = rng or random.Random()
    scenarios_choisis = _valider_scenarios(scenarios, nombre_anomalies, generateur)
    df_mod = df_brut.copy().sort_index()

    if jour_reference is not None:
        jour = pd.Timestamp(jour_reference).normalize()
    elif not df_mod.empty:
        jour = df_mod.index.min().normalize()
    else:
        jour = pd.Timestamp("2010-11-04")

    nouveaux_evenements: list[tuple[pd.Timestamp, str, str]] = []

    # 1. Sortie inhabituelle : ouverture de D001 entre 1 h et 5 h
    if "sortie_inhabituelle" in scenarios_choisis:
        ts_sortie = jour + pd.Timedelta(hours=1, minutes=20)
        nouveaux_evenements.extend(
            [
                (ts_sortie - pd.Timedelta(seconds=15), "M030", "ON"),
                (ts_sortie - pd.Timedelta(seconds=5), "M030", "OFF"),
                (ts_sortie, "D001", "OPEN"),
                (ts_sortie + pd.Timedelta(seconds=6), "D001", "CLOSE"),
            ]
        )

    # 2. Activité nocturne : > 10 activations entre 2 h et 5 h
    if "activite_nocturne" in scenarios_choisis:
        ts_nuit = jour + pd.Timedelta(hours=3, minutes=2)
        capteurs_nuit = CAPTEURS_PAR_PIECE["Chambre"]
        for k in range(15):
            capteur = capteurs_nuit[k % len(capteurs_nuit)]
            t_on = ts_nuit + pd.Timedelta(seconds=k * 45)
            nouveaux_evenements.append((t_on, capteur, "ON"))
            nouveaux_evenements.append((t_on + pd.Timedelta(seconds=15), capteur, "OFF"))

    # 3. Inactivité prolongée : supprime les capteurs d'activité sur > seuil en journée
    if "inactivite_prolongee" in scenarios_choisis:
        debut_silence = jour + pd.Timedelta(hours=8, minutes=30)
        fin_silence = debut_silence + pd.Timedelta(hours=seuil_inactivite_heures + 1)
        if not df_mod.empty:
            masque_silence = (
                (df_mod.index >= debut_silence)
                & (df_mod.index < fin_silence)
                & (~df_mod["capteur"].map(est_capteur_temperature))
            )
            df_mod = df_mod.loc[~masque_silence]
        # Garantit une activité juste avant et juste après le silence
        nouveaux_evenements.extend(
            [
                (debut_silence - pd.Timedelta(minutes=15), "M018", "ON"),
                (debut_silence - pd.Timedelta(minutes=12), "M018", "OFF"),
                (fin_silence + pd.Timedelta(minutes=5), "M021", "ON"),
                (fin_silence + pd.Timedelta(minutes=8), "M021", "OFF"),
            ]
        )

    # 4. Routine de repas absente : supprime Cuisine > seuil_sans_repas_heures en journée
    if "routine_repas_absente" in scenarios_choisis:
        # Utilise le lendemain si un autre scénario de journée est demandé pour éviter les collisions
        autre_scenario_jour = (
            "inactivite_prolongee" in scenarios_choisis
            or "activite_excessive" in scenarios_choisis
        )
        jour_repas = jour + pd.Timedelta(days=1) if autre_scenario_jour else jour
        debut_sans_cuisine = jour_repas + pd.Timedelta(hours=8, minutes=30)
        fin_sans_cuisine = debut_sans_cuisine + pd.Timedelta(
            hours=seuil_sans_repas_heures + 2
        )
        if not df_mod.empty:
            masque_cuisine = (
                (df_mod.index >= debut_sans_cuisine)
                & (df_mod.index <= fin_sans_cuisine)
                & (df_mod["capteur"].isin(CAPTEURS_CUISINE))
            )
            df_mod.loc[masque_cuisine, "capteur"] = "M021"

        # Passage matinal en Cuisine à 8h05 puis présence régulière au Salon sans Cuisine
        nouveaux_evenements.extend(
            [
                (jour_repas + pd.Timedelta(hours=8, minutes=5), "M018", "ON"),
                (jour_repas + pd.Timedelta(hours=8, minutes=8), "M018", "OFF"),
            ]
        )
        for decalage_h in range(2, int(seuil_sans_repas_heures) + 3, 2):
            ts_salon = jour_repas + pd.Timedelta(hours=8 + decalage_h, minutes=5)
            if ts_salon.hour < 21:
                nouveaux_evenements.append((ts_salon, "M021", "ON"))
                nouveaux_evenements.append(
                    (ts_salon + pd.Timedelta(minutes=2), "M021", "OFF")
                )

    # 5. Activité excessive : pic de mouvements dans le Salon en journée
    if "activite_excessive" in scenarios_choisis:
        jour_pic = jour
        # Passage en Cuisine dans une fenêtre dédiée (14h30-15h00) pour éviter que
        # routine_repas_absente ne masque le pic du Salon à 19h00.
        nouveaux_evenements.extend(
            [
                (jour_pic + pd.Timedelta(hours=14, minutes=35), "M018", "ON"),
                (jour_pic + pd.Timedelta(hours=14, minutes=38), "M018", "OFF"),
            ]
        )
        # Garantit plusieurs fenêtres normales dans le Salon pour établir un IQR stable
        for heure_normale in (14, 15, 16, 17, 18):
            ts_norm = jour_pic + pd.Timedelta(hours=heure_normale, minutes=5)
            nouveaux_evenements.append((ts_norm, "M021", "ON"))
            nouveaux_evenements.append((ts_norm + pd.Timedelta(seconds=20), "M021", "OFF"))
            nouveaux_evenements.append((ts_norm + pd.Timedelta(minutes=5), "M022", "ON"))
            nouveaux_evenements.append(
                (ts_norm + pd.Timedelta(minutes=5, seconds=20), "M022", "OFF")
            )

        ts_pic = jour_pic + pd.Timedelta(hours=19, minutes=2)
        capteurs_salon = CAPTEURS_PAR_PIECE["Salon"]
        for k in range(30):
            capteur = capteurs_salon[k % len(capteurs_salon)]
            t_on = ts_pic + pd.Timedelta(seconds=k * 30)
            nouveaux_evenements.append((t_on, capteur, "ON"))
            nouveaux_evenements.append((t_on + pd.Timedelta(seconds=10), capteur, "OFF"))

    if nouveaux_evenements:
        df_ajouts = pd.DataFrame(
            nouveaux_evenements, columns=["timestamp", "capteur", "valeur"]
        ).set_index("timestamp")
        df_mod = pd.concat([df_mod, df_ajouts]).sort_index()

    return df_mod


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