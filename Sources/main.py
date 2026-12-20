//je complète
import argparse
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

_sources_dir = str(Path(__file__).resolve().parent)
if _sources_dir not in sys.path:
    sys.path.insert(0, _sources_dir)

from DB import SessionLocal
from ML import execute_Baseline, extraire_alertes_baseline
from gestion.alertes import GestionnaireAlertes
from traitement import CHEMIN_ARUBA, charger_donnees, construire_dataframe_fenetres


def executer_pipeline_baseline(
    df_brut: pd.DataFrame,
    personne_surveillee_id: int,
    db_session=None,
    sender=None,
    duree_fenetre: pd.Timedelta = pd.Timedelta(minutes=30),
    seuil_inactivite_heures: float = 4,
    seuil_sans_repas_heures: float = 8,
) -> dict:
    """
    Exécute la chaîne complète :
      1. Prétraitement des données CASAS Aruba (construire_dataframe_fenetres)
      2. Détection des 5 scénarios via execute_Baseline()
      3. Regroupement des épisodes d'anomalies (extraire_alertes_baseline)
      4. Création, dédoublonnage et notification via GestionnaireAlertes
    """
    df_fenetres = construire_dataframe_fenetres(df_brut, duree_frame=duree_fenetre)
    df_eval = execute_Baseline(
        df_fenetres,
        seuil_inactivite_heures=seuil_inactivite_heures,
        seuil_sans_repas_heures=seuil_sans_repas_heures,
    )
    alertes_detectees = extraire_alertes_baseline(
        df_eval, duree_fenetre_secondes=duree_fenetre.total_seconds()
    )

    fermer_session = db_session is None
    session = db_session or SessionLocal()
    resultats_alertes = []

    try:
        gestionnaire = GestionnaireAlertes(session, sender=sender)
        for alerte in alertes_detectees:
            resultat = gestionnaire.creer_depuis_prediction(
                personne_surveillee_id=personne_surveillee_id,
                type_anomalie=alerte["type_anomalie"],
                score_anomalie=alerte["score_anomalie"],
                debut=alerte["debut"],
                duree_estimee=alerte["duree_estimee"],
            )
            resultats_alertes.append(resultat)
    finally:
        if fermer_session:
            session.close()

    return {
        "fenetres": df_fenetres,
        "evaluations": df_eval,
        "alertes_detectees": alertes_detectees,
        "resultats_alertes": resultats_alertes,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exécute le pipeline VigieHome (traitement -> baseline -> alertes)."
    )
    parser.add_argument(
        "--fichier",
        type=Path,
        default=CHEMIN_ARUBA,
        help="Chemin du fichier CASAS Aruba (défaut : Data/aruba.txt).",
    )
    parser.add_argument(
        "--personne-id",
        type=int,
        required=True,
        help="Identifiant de la personne surveillée en base de données.",
    )
    parser.add_argument(
        "--fenetre-minutes",
        type=int,
        default=30,
        help="Durée d'une fenêtre temporelle en minutes (défaut : 30).",
    )
    args = parser.parse_args(argv)

    df_brut = charger_donnees(args.fichier)
    sortie = executer_pipeline_baseline(
        df_brut=df_brut,
        personne_surveillee_id=args.personne_id,
        duree_fenetre=pd.Timedelta(minutes=args.fenetre_minutes),
    )

    nb_creees = sum(1 for r in sortie["resultats_alertes"] if not r["doublon"])
    nb_doublons = sum(1 for r in sortie["resultats_alertes"] if r["doublon"])
    print(
        f"Pipeline terminé : {len(sortie['fenetres'])} fenêtres analysées, "
        f"{len(sortie['alertes_detectees'])} épisode(s) détecté(s), "
        f"{nb_creees} alerte(s) créée(s), {nb_doublons} doublon(s) ignoré(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
