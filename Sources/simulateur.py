import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from sqlalchemy.exc import SQLAlchemyError

from traitement import (
    CHEMIN_ARUBA,
    charger_donnees,
    construire_dataframe_fenetres,
    salle_du_capteur,
)


CallbackAlerte = Callable[
    [str, float, datetime, str, Optional[str]],
    object,
]


def _formater_duree(secondes: float) -> str:
    minutes = max(1, int(round(secondes / 60)))
    heures, reste = divmod(minutes, 60)
    if heures and reste:
        return f"{heures} h {reste:02d}"
    if heures:
        return f"{heures} h"
    return f"{reste} min"


class MoteurReplay:
    """Lit aruba.txt comme un flux temps réel accéléré."""

    VITESSES_AUTORISEES = frozenset({1, 5, 10, 60})

    def __init__(
        self,
        chemin: Path = CHEMIN_ARUBA,
        duree_fenetre: pd.Timedelta = pd.Timedelta(minutes=30),
        callback_alerte: Optional[CallbackAlerte] = None,
        horloge: Callable[[], float] = time.monotonic,
        sommeil: Callable[[float], None] = time.sleep,
    ):
        self.chemin = Path(chemin)
        self.duree_fenetre = pd.Timedelta(duree_fenetre)
        self.callback_alerte = callback_alerte
        self._horloge = horloge
        self._sommeil = sommeil
        self._verrou = threading.RLock()
        self._arret = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._charge = False
        self._erreur_source: Optional[str] = None
        self._derniere_erreur: Optional[str] = None
        self._evenements_bruts: list[tuple[datetime, str, str]] = []
        self._fenetres: dict[datetime, dict] = {}
        self._fenetres_df = pd.DataFrame()
        self._evaluation = pd.DataFrame()
        self._cache_comparaison: Optional[dict] = None
        self._seuil_cache: Optional[float] = None
        self._premier_timestamp: Optional[datetime] = None
        self._dernier_timestamp: Optional[datetime] = None

        self._index_evenement = 0
        self._temps_simule: Optional[datetime] = None
        self._ancrage_reel: Optional[float] = None
        self._en_cours = False
        self._vitesse = 1
        self._seuil = 0.65
        self._score_courant = 0.0
        self._type_courant: Optional[str] = None
        self._type_episode: Optional[str] = None
        self._piece_active: Optional[str] = None
        self._derniere_activite = ""
        self._historique_scores: list[dict] = []
        self._evenements_recents: list[dict] = []

    def configurer_callback_alerte(
        self,
        callback: Optional[CallbackAlerte],
    ) -> None:
        with self._verrou:
            self.callback_alerte = callback

    def demarrer(self) -> dict:
        with self._verrou:
            if not self._charge:
                self._charger()
            if self._en_cours:
                return self.etat()

            self._en_cours = True
            self._ancrage_reel = self._horloge()
            if self._thread is None or not self._thread.is_alive():
                self._arret.clear()
                self._thread = threading.Thread(
                    target=self._boucle_replay,
                    name="vigiehome-replay",
                    daemon=True,
                )
                self._thread.start()
            return self.etat()

    def pause(self) -> dict:
        with self._verrou:
            self._en_cours = False
            self._ancrage_reel = None
            return self.etat()

    def reinitialiser(self) -> dict:
        with self._verrou:
            if not self._charge:
                self._charger()
            self._en_cours = False
            self._ancrage_reel = None
            self._index_evenement = 0
            self._temps_simule = self._premier_timestamp
            self._score_courant = 0.0
            self._type_courant = None
            self._type_episode = None
            self._piece_active = None
            self._derniere_activite = ""
            self._historique_scores = []
            self._evenements_recents = []
            self._derniere_erreur = None
            return self.etat()

    def changer_vitesse(self, vitesse: int) -> dict:
        if vitesse not in self.VITESSES_AUTORISEES:
            raise ValueError("La vitesse doit être 1, 5, 10 ou 60.")
        with self._verrou:
            self._vitesse = vitesse
            if self._en_cours:
                self._ancrage_reel = self._horloge()
            return self.etat()

    def changer_seuil(self, seuil: float) -> dict:
        if not 0.0 <= seuil <= 1.0:
            raise ValueError("Le seuil doit être compris entre 0 et 1.")
        with self._verrou:
            self._seuil = float(seuil)
            self._cache_comparaison = None
            self._seuil_cache = None
            return self.etat()

    def injecter_anomalie(
        self,
        type_anomalie: str,
        score: float,
        piece: Optional[str] = None,
    ) -> dict:
        """Affiche une anomalie injectée dans l'état temps réel du dashboard."""
        if not 0.0 <= score <= 1.0:
            raise ValueError("Le score doit être compris entre 0 et 1.")

        with self._verrou:
            if not self._charge:
                self._charger()

            self._score_courant = round(float(score), 3)
            self._type_courant = type_anomalie
            self._type_episode = type_anomalie
            self._piece_active = piece or self._piece_active
            self._derniere_activite = f"Injection : {type_anomalie}"
            self._derniere_erreur = None

            timestamp = self._temps_simule or datetime.now()
            self._historique_scores.append(
                {
                    "timestamp": timestamp.strftime("%H:%M:%S"),
                    "score": self._score_courant,
                }
            )
            self._historique_scores = self._historique_scores[-100:]
            self._evenements_recents.append(
                {
                    "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "sensor": "INJECTION",
                    "value": type_anomalie,
                    "room": self._piece_active,
                    "score": self._score_courant,
                }
            )
            self._evenements_recents = self._evenements_recents[-100:]
            return self.etat()

    def etat(self) -> dict:
        with self._verrou:
            if not self._charge:
                return {
                    "status": "Indisponible",
                    "severity": "Normal",
                    "current_score": 0.0,
                    "threshold": self._seuil,
                    "active_room": None,
                    "last_activity": "",
                    "simulation_time": None,
                    "score_history": [],
                    "running": False,
                    "speed": self._vitesse,
                    "error": self._erreur_source,
                }

            est_anomalie = self._score_courant >= self._seuil
            if not est_anomalie:
                severite = "Normal"
            elif self._score_courant < self._seuil + 0.15:
                severite = "Faible"
            elif self._score_courant < self._seuil + 0.30:
                severite = "Moyen"
            else:
                severite = "Élevé"

            return {
                "status": "Anomalie" if est_anomalie else "Normal",
                "severity": severite,
                "current_score": round(self._score_courant, 3),
                "threshold": self._seuil,
                "active_room": self._piece_active,
                "last_activity": self._derniere_activite,
                "simulation_time": (
                    self._temps_simule.strftime("%Y-%m-%d %H:%M:%S")
                    if self._temps_simule is not None
                    else None
                ),
                "score_history": list(self._historique_scores),
                "running": self._en_cours,
                "speed": self._vitesse,
                "error": self._derniere_erreur,
            }

    def evenements(self) -> list[dict]:
        with self._verrou:
            return list(self._evenements_recents)

    def _charger_si_necessaire(self) -> bool:
        if self._charge:
            return True
        try:
            self._charger()
            return True
        except (FileNotFoundError, OSError, ValueError, RuntimeError):
            return False

    def _comparaison_modeles(self) -> Optional[dict]:
        if self._fenetres_df.empty or len(self._fenetres_df) < 2:
            return None
        if self._cache_comparaison is not None and self._seuil_cache == self._seuil:
            return self._cache_comparaison
        from ML import comparer_modeles

        self._cache_comparaison = comparer_modeles(
            self._fenetres_df, seuil=self._seuil
        )
        self._seuil_cache = self._seuil
        return self._cache_comparaison

    def distribution_scores(self) -> dict:
        with self._verrou:
            self._charger_si_necessaire()
            comparaison = self._comparaison_modeles()
            if comparaison is not None:
                return comparaison["scores_distribution"]["Baseline"]

            labels = [f"{index / 10:.1f}" for index in range(10)]
            normal = [0] * len(labels)
            anormal = [0] * len(labels)

            if self._evaluation.empty:
                return {"bins": labels, "normal": normal, "anormal": anormal}

            for score in self._evaluation["score_anomalie_baseline"].dropna():
                valeur = max(0.0, min(1.0, float(score)))
                index = min(int(valeur * 10), 9)
                if valeur >= self._seuil:
                    anormal[index] += 1
                else:
                    normal[index] += 1

            return {"bins": labels, "normal": normal, "anormal": anormal}

    def metriques_modele(self) -> list[dict]:
        with self._verrou:
            self._charger_si_necessaire()
            if not self._evaluation.empty and "anomalie_reelle" in self._evaluation:
                from ML import evaluer_modele

                return [
                    evaluer_modele(
                        self._evaluation,
                        colonne_verite_terrain="anomalie_reelle",
                        colonne_pred="prediction_baseline",
                        nom_modele="Baseline",
                        verbose=False,
                    )
                ]

            comparaison = self._comparaison_modeles()
            if comparaison is not None:
                return comparaison["metrics"]
            return []

    def _charger(self) -> None:
        try:
            brut = charger_donnees(self.chemin)
            if brut.empty:
                raise ValueError("Le fichier Aruba ne contient aucune donnée.")

            try:
                from ML import execute_Baseline
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "La dépendance scikit-learn est requise pour lancer le replay."
                ) from exc

            fenetres = construire_dataframe_fenetres(
                brut,
                duree_frame=self.duree_fenetre,
            )
            evaluation = execute_Baseline(fenetres)
            if evaluation.empty:
                raise ValueError("Aucune fenêtre n'a pu être créée.")

            fenetres_par_timestamp = {}
            for row in evaluation.itertuples(index=False):
                fenetres_par_timestamp[pd.Timestamp(row.timestamp).to_pydatetime()] = {
                    "score": float(
                        getattr(row, "score_anomalie_baseline", 0.0) or 0.0
                    ),
                    "type": getattr(row, "type_anomalie_baseline", None),
                    "piece": getattr(row, "piece_dominante", None),
                }

            evenements = [
                (timestamp.to_pydatetime(), str(capteur), str(valeur))
                for timestamp, capteur, valeur in brut[
                    ["capteur", "valeur"]
                ].itertuples(index=True, name=None)
            ]

            self._evenements_bruts = evenements
            self._fenetres = fenetres_par_timestamp
            self._fenetres_df = fenetres
            self._evaluation = evaluation
            self._cache_comparaison = None
            self._seuil_cache = None
            self._premier_timestamp = evenements[0][0]
            self._dernier_timestamp = evenements[-1][0]
            self._temps_simule = self._premier_timestamp
            self._charge = True
            self._erreur_source = None
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
            self._erreur_source = str(exc)
            raise

    def _boucle_replay(self) -> None:
        while not self._arret.is_set():
            self._sommeil(0.05)
            callbacks = []

            with self._verrou:
                if not self._en_cours:
                    continue

                maintenant = self._horloge()
                ecoule = max(0.0, maintenant - (self._ancrage_reel or maintenant))
                self._ancrage_reel = maintenant
                if self._temps_simule is not None:
                    self._temps_simule += timedelta(
                        seconds=ecoule * self._vitesse
                    )
                callbacks = self._traiter_evenements()

            for callback_data in callbacks:
                self._executer_callback(callback_data)

    def _traiter_evenements(self) -> list[tuple]:
        callbacks = []
        while self._index_evenement < len(self._evenements_bruts):
            timestamp, capteur, valeur = self._evenements_bruts[
                self._index_evenement
            ]
            if self._temps_simule is None or timestamp > self._temps_simule:
                break

            self._index_evenement += 1
            debut_fenetre = self._debut_fenetre(timestamp)
            informations = self._fenetres.get(debut_fenetre, {})
            score = float(informations.get("score", 0.0))
            type_anomalie = informations.get("type")
            piece = salle_du_capteur(capteur)

            self._score_courant = score
            self._type_courant = type_anomalie
            self._piece_active = piece or self._piece_active
            self._derniere_activite = f"{capteur} {valeur}"

            self._historique_scores.append(
                {
                    "timestamp": timestamp.strftime("%H:%M:%S"),
                    "score": round(score, 3),
                }
            )
            self._historique_scores = self._historique_scores[-100:]

            self._evenements_recents.append(
                {
                    "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "sensor": capteur,
                    "value": valeur,
                    "room": piece,
                    "score": round(score, 3),
                }
            )
            self._evenements_recents = self._evenements_recents[-100:]

            if type_anomalie and type_anomalie != self._type_episode:
                callbacks.append(
                    (
                        type_anomalie,
                        score,
                        timestamp,
                        _formater_duree(self.duree_fenetre.total_seconds()),
                        piece,
                    )
                )
            self._type_episode = type_anomalie

        return callbacks

    def _debut_fenetre(self, timestamp: datetime) -> datetime:
        debut_journee = timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
        numero_fenetre = int(
            (timestamp - debut_journee) // self.duree_fenetre
        )
        return debut_journee + numero_fenetre * self.duree_fenetre

    def _executer_callback(self, donnees: tuple) -> None:
        callback = self.callback_alerte
        if callback is None:
            return
        try:
            callback(*donnees)
        except (SQLAlchemyError, ValueError) as exc:
            with self._verrou:
                self._derniere_erreur = str(exc)


simulateur = MoteurReplay()
