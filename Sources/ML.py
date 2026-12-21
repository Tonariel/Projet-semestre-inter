import random
from typing import Iterable, Optional, Sequence

import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


SCENARIOS_BASELINE = (
    "inactivite_prolongee",
    "activite_nocturne",
    "sortie_inhabituelle",
    "activite_excessive",
    "routine_repas_absente",
)

COLONNES_REQUISES_BASELINE = (
    "timestamp",
    "inactivite",
    "niveau_activite",
    "piece_dominante",
)


def formater_duree(secondes: float) -> str:
    """Convertit une durée en secondes en libellé lisible (ex. '4 h 30' ou '30 min')."""
    total_minutes = max(1, int(round(secondes / 60)))
    heures, minutes = divmod(total_minutes, 60)
    if heures and minutes:
        return f"{heures} h {minutes:02d}"
    if heures:
        return f"{heures} h"
    return f"{minutes} min"


def execute_Baseline(df, seuil_inactivite_heures=4, seuil_sans_repas_heures=8):
    """
    Applique un modèle de référence basé sur des règles et l'IQR
    pour détecter les 5 scénarios d'anomalies retenus :
      1. inactivite_prolongee
      2. activite_nocturne
      3. sortie_inhabituelle
      4. activite_excessive (IQR par pièce)
      5. routine_repas_absente
    """
    colonnes_manquantes = [
        col for col in COLONNES_REQUISES_BASELINE if col not in df.columns
    ]
    if colonnes_manquantes:
        raise ValueError(
            "Colonnes manquantes pour execute_Baseline : "
            + ", ".join(colonnes_manquantes)
        )

    if df.empty:
        df_vide = df.copy()
        df_vide["prediction_baseline"] = pd.Series(dtype="int64")
        df_vide["type_anomalie_baseline"] = pd.Series(dtype="object")
        df_vide["score_anomalie_baseline"] = pd.Series(dtype="float64")
        return df_vide

    df_eval = df.copy()
    df_eval["timestamp"] = pd.to_datetime(df_eval["timestamp"])
    df_eval = df_eval.sort_values("timestamp").reset_index(drop=True)
    df_eval["prediction_baseline"] = 0
    df_eval["type_anomalie_baseline"] = None
    df_eval["score_anomalie_baseline"] = 0.0

    heure = df_eval["timestamp"].dt.hour
    est_le_jour = (heure >= 8) & (heure < 21)

    # 1. Inactivité prolongée (> 4h en journée)
    seuil_inactivite = seuil_inactivite_heures * 3600
    masque_inactivite = (df_eval["inactivite"] > seuil_inactivite) & est_le_jour

    # 2. Activité nocturne (activité élevée entre 2h et 5h)
    masque_nuit = ((heure >= 2) & (heure <= 5)) & (df_eval["niveau_activite"] > 10)

    # 3. Sortie inhabituelle (porte d'entrée entre 1h et 5h)
    masque_sortie = ((heure >= 1) & (heure <= 5)) & (
        df_eval["piece_dominante"] == "Porte_Entree"
    )

    # 4. Activité excessive (règle IQR par pièce, hors Inactif)
    masque_excessive = pd.Series(False, index=df_eval.index)
    limites_iqr = pd.Series(np.nan, index=df_eval.index, dtype="float64")
    for piece in df_eval["piece_dominante"].dropna().unique():
        if piece == "Inactif":
            continue
        donnees_piece = df_eval[df_eval["piece_dominante"] == piece]
        Q1 = donnees_piece["niveau_activite"].quantile(0.25)
        Q3 = donnees_piece["niveau_activite"].quantile(0.75)
        IQR = Q3 - Q1
        limite_haute = Q3 + 1.5 * IQR

        masque_piece = df_eval["piece_dominante"] == piece
        limites_iqr.loc[masque_piece] = limite_haute
        masque_excessive = masque_excessive | (
            masque_piece & (df_eval["niveau_activite"] > limite_haute)
        )

    # 5. Routine de repas absente (aucun passage en Cuisine depuis > 8h, vérifié entre 11h et 21h)
    dernier_passage_cuisine = (
        df_eval["timestamp"].where(df_eval["piece_dominante"] == "Cuisine").ffill()
    )
    # Si aucun passage en cuisine n'a encore eu lieu depuis le début du dataset, on prend le début de la journée
    debut_journee = df_eval["timestamp"].dt.normalize() + pd.Timedelta(hours=8)
    reference_cuisine = dernier_passage_cuisine.fillna(debut_journee)
    temps_sans_cuisine = (df_eval["timestamp"] - reference_cuisine).dt.total_seconds()

    seuil_sans_repas = seuil_sans_repas_heures * 3600
    masque_repas_absent = (
        (heure >= 11) & (heure < 21) & (temps_sans_cuisine > seuil_sans_repas)
    )

    # Attribution du type d'anomalie et d'un score continu (du moins prioritaire au plus prioritaire)
    if masque_excessive.any():
        ratio_excessive = (
            df_eval.loc[masque_excessive, "niveau_activite"]
            / limites_iqr.loc[masque_excessive].clip(lower=1.0)
        )
        df_eval.loc[masque_excessive, "type_anomalie_baseline"] = "activite_excessive"
        df_eval.loc[masque_excessive, "score_anomalie_baseline"] = np.clip(
            0.55 + 0.15 * (ratio_excessive - 1.0), 0.60, 0.85
        )

    if masque_repas_absent.any():
        ratio_repas = temps_sans_cuisine.loc[masque_repas_absent] / max(
            seuil_sans_repas, 1.0
        )
        df_eval.loc[masque_repas_absent, "type_anomalie_baseline"] = (
            "routine_repas_absente"
        )
        df_eval.loc[masque_repas_absent, "score_anomalie_baseline"] = np.clip(
            0.65 + 0.20 * (ratio_repas - 1.0), 0.70, 0.92
        )

    if masque_nuit.any():
        ratio_nuit = df_eval.loc[masque_nuit, "niveau_activite"] / 10.0
        df_eval.loc[masque_nuit, "type_anomalie_baseline"] = "activite_nocturne"
        df_eval.loc[masque_nuit, "score_anomalie_baseline"] = np.clip(
            0.65 + 0.15 * (ratio_nuit - 1.0), 0.70, 0.95
        )

    if masque_sortie.any():
        df_eval.loc[masque_sortie, "type_anomalie_baseline"] = "sortie_inhabituelle"
        df_eval.loc[masque_sortie, "score_anomalie_baseline"] = 0.90

    if masque_inactivite.any():
        ratio_inactivite = df_eval.loc[masque_inactivite, "inactivite"] / max(
            seuil_inactivite, 1.0
        )
        df_eval.loc[masque_inactivite, "type_anomalie_baseline"] = (
            "inactivite_prolongee"
        )
        df_eval.loc[masque_inactivite, "score_anomalie_baseline"] = np.clip(
            0.80 + 0.15 * (ratio_inactivite - 1.0), 0.85, 1.00
        )

    masque_global = (
        masque_inactivite
        | masque_nuit
        | masque_sortie
        | masque_excessive
        | masque_repas_absent
    )
    df_eval.loc[masque_global, "prediction_baseline"] = 1

    return df_eval


def extraire_alertes_baseline(
    df_eval: pd.DataFrame,
    duree_fenetre_secondes: Optional[float] = None,
) -> list[dict]:
    """
    Regroupe les fenêtres consécutives détectées par execute_Baseline() en
    événements d'alerte prêts pour GestionnaireAlertes ou POST /alerts.
    """
    if df_eval.empty or "prediction_baseline" not in df_eval.columns:
        return []

    df_trie = df_eval.sort_values("timestamp").reset_index(drop=True)
    if duree_fenetre_secondes is None:
        if "duree_fenetre" in df_trie.columns and not df_trie["duree_fenetre"].dropna().empty:
            duree_fenetre_secondes = float(df_trie["duree_fenetre"].dropna().iloc[0])
        elif len(df_trie) >= 2:
            diff = (df_trie["timestamp"].iloc[1] - df_trie["timestamp"].iloc[0]).total_seconds()
            duree_fenetre_secondes = diff if diff > 0 else 1800.0
        else:
            duree_fenetre_secondes = 1800.0

    alertes = []
    courante = None

    for row in df_trie.itertuples(index=False):
        est_anomalie = bool(getattr(row, "prediction_baseline", 0))
        type_anomalie = getattr(row, "type_anomalie_baseline", None)

        if not est_anomalie or not type_anomalie:
            if courante is not None:
                alertes.append(courante)
                courante = None
            continue

        ts = pd.Timestamp(row.timestamp).to_pydatetime()
        score = float(getattr(row, "score_anomalie_baseline", 0.0) or 0.0)
        inactivite_val = float(getattr(row, "inactivite", 0.0) or 0.0)
        piece = getattr(row, "piece_dominante", None)

        if courante is not None and courante["type_anomalie"] == type_anomalie:
            courante["nb_fenetres"] += 1
            courante["score_anomalie"] = round(
                max(courante["score_anomalie"], score), 3
            )
            courante["inactivite_max"] = max(courante["inactivite_max"], inactivite_val)
        else:
            if courante is not None:
                alertes.append(courante)
            courante = {
                "type_anomalie": type_anomalie,
                "score_anomalie": round(score, 3),
                "debut": ts,
                "nb_fenetres": 1,
                "inactivite_max": inactivite_val,
                "piece": piece,
            }

    if courante is not None:
        alertes.append(courante)

    resultats = []
    for alerte in alertes:
        duree_sec = alerte["nb_fenetres"] * duree_fenetre_secondes
        if alerte["type_anomalie"] == "inactivite_prolongee":
            duree_sec = max(duree_sec, alerte["inactivite_max"])
        resultats.append(
            {
                "type_anomalie": alerte["type_anomalie"],
                "score_anomalie": alerte["score_anomalie"],
                "debut": alerte["debut"],
                "duree_estimee": formater_duree(duree_sec),
                "piece": alerte["piece"],
            }
        )

    return resultats


COLONNES_NUMERIQUES_BASE_ML = (
    "niveau_activite",
    "nb_capteurs_actifs",
    "inactivite",
    "duree_fenetre",
)


def preparer_features_ml(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Extrait les features numériques et temporelles pour les modèles ML à partir
    de DataFrames issus de construire_dataframe_fenetres().

    - Ajoute `heure`, `jour_semaine`, `heure_sin`, `heure_cos`.
    - Applique un one-hot encoding sur `piece_dominante` et aligne strictement
      les colonnes de `df_test` sur celles de `df_train` (fill_value=0).
    - Conserve intactes toutes les colonnes d'origine (`timestamp`, `anomalie_reelle`, etc.).
    """
    for nom, df_courant in (("df_train", df_train), ("df_test", df_test)):
        for col in ("timestamp", "piece_dominante"):
            if col not in df_courant.columns:
                raise ValueError(
                    f"Colonne requise manquante dans {nom} pour preparer_features_ml : {col}"
                )

    df_train_ml = df_train.copy()
    df_test_ml = df_test.copy()

    def _ajouter_features_temporelles(df_cible: pd.DataFrame) -> None:
        ts = pd.to_datetime(df_cible["timestamp"])
        df_cible["timestamp"] = ts
        heure_continue = ts.dt.hour + ts.dt.minute / 60.0
        df_cible["heure"] = ts.dt.hour.astype(float)
        df_cible["jour_semaine"] = ts.dt.dayofweek.astype(float)
        df_cible["heure_sin"] = np.sin(2.0 * np.pi * heure_continue / 24.0)
        df_cible["heure_cos"] = np.cos(2.0 * np.pi * heure_continue / 24.0)

    _ajouter_features_temporelles(df_train_ml)
    _ajouter_features_temporelles(df_test_ml)

    colonnes_base = [
        col for col in COLONNES_NUMERIQUES_BASE_ML if col in df_train_ml.columns
    ]
    for col in colonnes_base:
        df_train_ml[col] = pd.to_numeric(df_train_ml[col], errors="coerce").fillna(0.0)
        if col not in df_test_ml.columns:
            df_test_ml[col] = 0.0
        else:
            df_test_ml[col] = pd.to_numeric(df_test_ml[col], errors="coerce").fillna(0.0)

    dummies_train = pd.get_dummies(
        df_train_ml["piece_dominante"].fillna("Inactif").astype(str),
        prefix="piece",
        dtype=float,
    )
    dummies_test = pd.get_dummies(
        df_test_ml["piece_dominante"].fillna("Inactif").astype(str),
        prefix="piece",
        dtype=float,
    ).reindex(columns=dummies_train.columns, fill_value=0.0)

    # Supprime d'éventuelles colonnes piece_* préexistantes avant concaténation
    cols_piece = list(dummies_train.columns)
    df_train_ml = df_train_ml.drop(columns=cols_piece, errors="ignore")
    df_test_ml = df_test_ml.drop(columns=cols_piece, errors="ignore")

    df_train_ml = pd.concat([df_train_ml, dummies_train], axis=1)
    df_test_ml = pd.concat([df_test_ml, dummies_test], axis=1)

    colonnes_temporelles = ["heure", "jour_semaine", "heure_sin", "heure_cos"]
    colonnes_features = colonnes_base + colonnes_temporelles + cols_piece

    return df_train_ml, df_test_ml, colonnes_features


def separer_train_test(
    df_fenetres: pd.DataFrame,
    ratio_train: float = 0.7,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Découpe chronologiquement `df_fenetres` (sans shuffle) en :
      - `df_train` : premiers `ratio_train` (comportement normal uniquement)
      - `df_test` : reste des fenêtres, sur lequel les 5 anomalies de la baseline
        sont injectées via `injecter_anomalies_fenetres()`.
    """
    if not 0.0 < ratio_train < 1.0:
        raise ValueError("ratio_train doit être strictement compris entre 0 et 1.")
    if "timestamp" not in df_fenetres.columns:
        raise ValueError("La colonne 'timestamp' est requise pour separer_train_test.")
    if len(df_fenetres) < 2:
        raise ValueError("df_fenetres doit contenir au moins 2 lignes.")

    from traitement import injecter_anomalies_fenetres

    df_trie = df_fenetres.copy()
    df_trie["timestamp"] = pd.to_datetime(df_trie["timestamp"])
    df_trie = df_trie.sort_values("timestamp").reset_index(drop=True)

    idx_split = int(len(df_trie) * ratio_train)
    idx_split = max(1, min(idx_split, len(df_trie) - 1))

    df_train = df_trie.iloc[:idx_split].copy().reset_index(drop=True)
    df_test_brut = df_trie.iloc[idx_split:].copy().reset_index(drop=True)
    df_test = injecter_anomalies_fenetres(df_test_brut, rng=random.Random(seed))

    return df_train, df_test


def normaliser_scores(scores_train, scores_test) -> np.ndarray:
    """
    Normalise `scores_test` dans [0, 1] à partir du min et du max de `scores_train`
    (avec nettoyage des NaN/Inf et écrêtage via `np.clip`).
    """
    s_train = np.nan_to_num(
        np.asarray(scores_train, dtype=float), nan=0.0, posinf=0.0, neginf=0.0
    )
    s_test = np.nan_to_num(
        np.asarray(scores_test, dtype=float), nan=0.0, posinf=0.0, neginf=0.0
    )

    if s_test.size == 0:
        return np.array([], dtype=float)
    if s_train.size == 0:
        return np.clip(s_test, 0.0, 1.0)

    min_train = float(np.min(s_train))
    max_train = float(np.max(s_train))
    amplitude = max_train - min_train

    if amplitude <= 0.0:
        return np.where(s_test > max_train, 1.0, 0.0).astype(float)

    return np.clip((s_test - min_train) / amplitude, 0.0, 1.0)


def _valider_seuil(seuil: float) -> float:
    """Valide et convertit un seuil de décision normalisé."""
    seuil = float(seuil)
    if not 0.0 <= seuil <= 1.0:
        raise ValueError("Le seuil doit être compris entre 0.0 et 1.0.")
    return seuil


def _normaliser_score_anomalie(scores_train, scores_eval) -> np.ndarray:
    """Alias interne conservé pour compatibilité ; délègue à `normaliser_scores`."""
    return normaliser_scores(scores_train, scores_eval)


def appliquer_seuil(
    df_resultats: pd.DataFrame,
    seuil: float = 0.5,
    colonne_score: str = "score_anomalie",
    colonne_pred: str = "prediction_ml",
) -> pd.DataFrame:
    """
    Applique un seuil de décision sur une colonne de score continu :
    `prediction_ml = (score >= seuil).astype(int)`.
    """
    if colonne_score not in df_resultats.columns:
        raise ValueError(f"Colonne de score introuvable : {colonne_score}")

    df_out = df_resultats.copy()
    df_out[colonne_pred] = (df_out[colonne_score] >= seuil).astype(int)
    return df_out


def calculer_delai_detection(
    df_eval: pd.DataFrame,
    colonne_verite_terrain: str = "anomalie_reelle",
    colonne_pred: str = "prediction_baseline",
) -> Optional[float]:
    """
    Repère chaque épisode continu où `colonne_verite_terrain == 1` et calcule
    le délai moyen (en minutes) entre le début de l'épisode et la première
    fenêtre où `colonne_pred == 1`.

    Retourne `None` si aucun épisode n'est présent ou si aucun épisode n'a été détecté.
    """
    if df_eval.empty:
        return None

    df_trie = df_eval.copy()
    df_trie["timestamp"] = pd.to_datetime(df_trie["timestamp"])
    df_trie = df_trie.sort_values("timestamp").reset_index(drop=True)

    y_vrai = df_trie[colonne_verite_terrain].astype(int).to_numpy()
    y_pred = df_trie[colonne_pred].astype(int).to_numpy()
    timestamps = df_trie["timestamp"].to_numpy()

    delais_minutes: list[float] = []
    en_episode = False
    debut_episode = None
    episode_detecte = False

    for i in range(len(df_trie)):
        if y_vrai[i] == 1:
            if not en_episode:
                en_episode = True
                debut_episode = timestamps[i]
                episode_detecte = False
            if not episode_detecte and y_pred[i] == 1:
                delai_sec = (
                    pd.Timestamp(timestamps[i]) - pd.Timestamp(debut_episode)
                ).total_seconds()
                delais_minutes.append(max(0.0, delai_sec / 60.0))
                episode_detecte = True
        else:
            en_episode = False
            debut_episode = None
            episode_detecte = False

    if not delais_minutes:
        return None
    return float(np.mean(delais_minutes))


def evaluer_modele(
    df_eval: pd.DataFrame,
    colonne_verite_terrain: str = "anomalie_reelle",
    colonne_pred: str = "prediction_baseline",
    nom_modele: str = "Baseline",
    verbose: bool = True,
) -> dict:
    """
    Compare les prédictions d'un modèle avec les vraies anomalies injectées
    et retourne un dictionnaire compatible avec `GET /model/metrics`.
    """
    y_vrai = df_eval[colonne_verite_terrain].astype(int)
    y_pred = df_eval[colonne_pred].astype(int)

    precision = float(precision_score(y_vrai, y_pred, zero_division=0))
    rappel = float(recall_score(y_vrai, y_pred, zero_division=0))
    f1 = float(f1_score(y_vrai, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_vrai, y_pred, labels=[0, 1]).ravel()

    ts = pd.to_datetime(df_eval["timestamp"])
    nb_jours = int((ts.max() - ts.min()).days) if not ts.empty else 0
    if nb_jours <= 0:
        nb_jours = 1
    fp_par_jour = float(fp) / nb_jours

    delai_min = calculer_delai_detection(
        df_eval,
        colonne_verite_terrain=colonne_verite_terrain,
        colonne_pred=colonne_pred,
    )
    delai_str = f"{delai_min:.1f} min" if delai_min is not None else "N/A"

    if verbose:
        print(f"\n=== RAPPORT D'ÉVALUATION : {nom_modele.upper()} ===")
        print(f"Précision : {precision:.2f} (Quand l'alarme sonne, est-ce justifié ?)")
        print(f"Rappel    : {rappel:.2f} (Combien de vraies anomalies ont été détectées ?)")
        print(f"F1-Score  : {f1:.2f} (Le compromis global)")
        print(f"Délai moy.: {delai_str}")
        print("-" * 40)
        print(f"Faux Négatifs (Ratés) : {fn}")
        print(f"Faux Positifs (Total) : {fp}")
        print(f"Faux Positifs / Jour  : {fp_par_jour:.2f}")
        print("=======================================\n")

    return {
        "model": nom_modele,
        "precision": round(precision, 4),
        "recall": round(rappel, 4),
        "f1": round(f1, 4),
        "fp": int(fp),
        "fp_per_day": round(fp_par_jour, 4),
        "detection_delay": delai_str,
        "detection_delay_min": round(delai_min, 2) if delai_min is not None else None,
    }


def evaluer_seuils(
    df_resultats: pd.DataFrame,
    colonne_verite: str = "anomalie_reelle",
    seuils: Optional[Sequence[float]] = None,
) -> list[dict]:
    """Affiche le F1 et les faux positifs par jour pour plusieurs seuils."""
    if colonne_verite not in df_resultats:
        raise ValueError(f"Colonne de vérité terrain absente : {colonne_verite}")
    if "score_anomalie" not in df_resultats:
        raise ValueError("La colonne score_anomalie est obligatoire.")
    if "timestamp" not in df_resultats:
        raise ValueError("La colonne timestamp est obligatoire.")

    seuils = np.arange(0.30, 0.901, 0.05) if seuils is None else seuils
    resultats = []
    y_vrai = df_resultats[colonne_verite]
    for seuil in seuils:
        seuil = _valider_seuil(seuil)
        y_pred = (df_resultats["score_anomalie"] >= seuil).astype(int)
        _, fp, _, _ = confusion_matrix(y_vrai, y_pred, labels=[0, 1]).ravel()
        nb_jours = max(
            1,
            (
                pd.to_datetime(df_resultats["timestamp"]).max()
                - pd.to_datetime(df_resultats["timestamp"]).min()
            ).days,
        )
        ligne = {
            "seuil": seuil,
            "f1_score": f1_score(y_vrai, y_pred, zero_division=0),
            "faux_positifs": int(fp),
            "faux_positifs_par_jour": fp / nb_jours,
        }
        resultats.append(ligne)
        print(
            f"Seuil={seuil:.2f} | F1-score={ligne['f1_score']:.2f} | "
            f"Faux positifs/jour={ligne['faux_positifs_par_jour']:.2f}"
        )
    return resultats


def executer_modele_ocsvm(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    colonnes_features: list[str],
    nu: float = 0.01,
    seuil: Optional[float] = 0.50,
):
    """
    Entraîne un modèle One-Class SVM sur les données normales, retourne des
    scores normalisés dans [0, 1] et applique un seuil configurable si fourni.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(df_train[colonnes_features])
    X_test_scaled = scaler.transform(df_test[colonnes_features])

    modele_svm = OneClassSVM(kernel="rbf", gamma="scale", nu=nu)
    modele_svm.fit(X_train_scaled)

    df_resultats = df_test.copy()
    scores_train_bruts = -modele_svm.decision_function(X_train_scaled)
    scores_test_bruts = -modele_svm.decision_function(X_test_scaled)
    df_resultats["score_anomalie"] = normaliser_scores(
        scores_train_bruts, scores_test_bruts
    )

    if seuil is not None:
        seuil_valide = _valider_seuil(seuil)
        df_resultats = appliquer_seuil(
            df_resultats,
            seuil=seuil_valide,
            colonne_score="score_anomalie",
            colonne_pred="prediction_ml",
        )
    else:
        predictions_brutes = modele_svm.predict(X_test_scaled)
        df_resultats["prediction_ml"] = np.where(predictions_brutes == -1, 1, 0)

    return df_resultats, modele_svm


def comparer_hyperparametres_ocsvm(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    colonnes_features: list[str],
    colonne_verite: str = "anomalie_reelle",
):
    """
    Teste différentes valeurs de 'nu' pour le One-Class SVM et affiche les performances.
    """
    valeurs_nu = [0.001, 0.01, 0.05, 0.1]

    print("=== COMPARAISON DES HYPERPARAMÈTRES (One-Class SVM) ===")
    for nu_val in valeurs_nu:
        df_res, _ = executer_modele_ocsvm(
            df_train, df_test, colonnes_features, nu=nu_val
        )
        metriques = evaluer_modele(
            df_res,
            colonne_verite_terrain=colonne_verite,
            colonne_pred="prediction_ml",
            nom_modele=f"One-Class SVM (nu={nu_val})",
            verbose=False,
        )
        print(
            f"Test avec nu={nu_val} -> F1-Score: {metriques['f1']:.2f} "
            f"| Faux Positifs/Jour: {metriques['fp_per_day']:.1f}"
        )


def executer_modele_if(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    colonnes_features: list[str],
    contamination: float = 0.01,
    seuil: Optional[float] = 0.50,
):
    """
    Entraîne un modèle Isolation Forest sur les données normales, retourne des
    scores normalisés dans [0, 1] et applique un seuil configurable si fourni.
    """
    modele_if = IsolationForest(
        n_estimators=100, contamination=contamination, random_state=42
    )
    modele_if.fit(df_train[colonnes_features])

    df_resultats = df_test.copy()
    scores_train_bruts = -modele_if.decision_function(df_train[colonnes_features])
    scores_test_bruts = -modele_if.decision_function(df_test[colonnes_features])
    df_resultats["score_anomalie"] = normaliser_scores(
        scores_train_bruts, scores_test_bruts
    )

    if seuil is not None:
        seuil_valide = _valider_seuil(seuil)
        df_resultats = appliquer_seuil(
            df_resultats,
            seuil=seuil_valide,
            colonne_score="score_anomalie",
            colonne_pred="prediction_ml",
        )
    else:
        predictions_brutes = modele_if.predict(df_test[colonnes_features])
        df_resultats["prediction_ml"] = np.where(predictions_brutes == -1, 1, 0)

    return df_resultats, modele_if


def comparer_hyperparametres_if(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    colonnes_features: list[str],
    colonne_verite: str = "anomalie_reelle",
):
    """
    Teste différentes valeurs de 'contamination' pour l'Isolation Forest.
    """
    valeurs_contamination = [0.001, 0.01, 0.05, 0.1]

    print("=== COMPARAISON DES HYPERPARAMÈTRES (Isolation Forest) ===")
    for cont in valeurs_contamination:
        df_res, _ = executer_modele_if(
            df_train, df_test, colonnes_features, contamination=cont
        )
        metriques = evaluer_modele(
            df_res,
            colonne_verite_terrain=colonne_verite,
            colonne_pred="prediction_ml",
            nom_modele=f"Isolation Forest (contamination={cont})",
            verbose=False,
        )
        print(
            f"Test avec contamination={cont} -> F1-Score: {metriques['f1']:.2f} "
            f"| Faux Positifs/Jour: {metriques['fp_per_day']:.1f}"
        )


def optimiser_seuil(
    df_resultats: pd.DataFrame,
    seuils: Optional[Iterable[float]] = None,
    colonne_verite_terrain: str = "anomalie_reelle",
    colonne_score: str = "score_anomalie",
    colonne_pred: str = "prediction_ml",
) -> dict:
    """
    Balaie plusieurs seuils de décision (par défaut 0.30 à 0.90 par pas de 0.05)
    et retourne les métriques associées (F1, FP/jour, précision, rappel, délai)
    ainsi que le meilleur seuil retenu.
    """
    if seuils is None:
        grille = [round(0.30 + 0.05 * i, 2) for i in range(13)]
    else:
        grille = [round(float(s), 4) for s in seuils]

    if not grille:
        raise ValueError("La liste des seuils à tester ne peut pas être vide.")

    resultats = []
    for s in grille:
        df_seuil = appliquer_seuil(
            df_resultats,
            seuil=s,
            colonne_score=colonne_score,
            colonne_pred=colonne_pred,
        )
        metriques = evaluer_modele(
            df_seuil,
            colonne_verite_terrain=colonne_verite_terrain,
            colonne_pred=colonne_pred,
            nom_modele=f"Seuil {s:.2f}",
            verbose=False,
        )
        entree = {
            "seuil": s,
            "precision": metriques["precision"],
            "recall": metriques["recall"],
            "f1": metriques["f1"],
            "fp": metriques["fp"],
            "fp_per_day": metriques["fp_per_day"],
            "detection_delay": metriques["detection_delay"],
            "detection_delay_min": metriques["detection_delay_min"],
        }
        resultats.append(entree)

    # Maximise le F1-score, puis minimise les faux positifs par jour en cas d'égalité
    meilleur = max(resultats, key=lambda r: (r["f1"], -r["fp_per_day"], r["seuil"]))
    return {
        "meilleur_seuil": meilleur["seuil"],
        "meilleures_metriques": meilleur,
        "resultats": resultats,
    }


def calculer_distribution_scores(
    df_eval: pd.DataFrame,
    colonne_score: str = "score_anomalie",
    colonne_verite_terrain: str = "anomalie_reelle",
    nb_bins: int = 10,
) -> dict:
    """
    Construit la distribution des scores normaux vs anormaux sur [0, 1]
    au format attendu par `GET /model/scores-distribution` de `dashboard.html`.
    """
    bornes = np.linspace(0.0, 1.0, nb_bins + 1)
    labels = [f"{b:.1f}" for b in bornes[:-1]]

    if df_eval.empty or colonne_score not in df_eval.columns:
        return {
            "bins": labels,
            "normal": [0] * nb_bins,
            "anormal": [0] * nb_bins,
        }

    scores = np.clip(df_eval[colonne_score].astype(float).to_numpy(), 0.0, 1.0)
    verite = df_eval[colonne_verite_terrain].astype(int).to_numpy()

    hist_normal, _ = np.histogram(scores[verite == 0], bins=bornes)
    hist_anormal, _ = np.histogram(scores[verite == 1], bins=bornes)

    return {
        "bins": labels,
        "normal": [int(v) for v in hist_normal],
        "anormal": [int(v) for v in hist_anormal],
    }


def comparer_modeles(
    df_fenetres: pd.DataFrame,
    seuil: float = 0.5,
    ratio_train: float = 0.7,
    seed: int = 42,
) -> dict:
    """
    Exécute le split chronologique puis évalue sur le même `df_test` les 3 approches :
      - Baseline
      - Isolation Forest
      - One-Class SVM

    Retourne un dictionnaire contenant la liste `metrics` (compatible `GET /model/metrics`)
    et `scores_distribution` (compatible `GET /model/scores-distribution`).
    """
    df_train, df_test = separer_train_test(
        df_fenetres, ratio_train=ratio_train, seed=seed
    )
    df_train_ml, df_test_ml, colonnes_features = preparer_features_ml(
        df_train, df_test
    )

    # 1. Baseline
    df_res_baseline = execute_Baseline(df_test)
    metriques_baseline = evaluer_modele(
        df_res_baseline,
        colonne_verite_terrain="anomalie_reelle",
        colonne_pred="prediction_baseline",
        nom_modele="Baseline",
        verbose=False,
    )
    dist_baseline = calculer_distribution_scores(
        df_res_baseline,
        colonne_score="score_anomalie_baseline",
        colonne_verite_terrain="anomalie_reelle",
    )

    # 2. Isolation Forest
    df_res_if, _ = executer_modele_if(
        df_train_ml, df_test_ml, colonnes_features, seuil=seuil
    )
    metriques_if = evaluer_modele(
        df_res_if,
        colonne_verite_terrain="anomalie_reelle",
        colonne_pred="prediction_ml",
        nom_modele="Isolation Forest",
        verbose=False,
    )
    dist_if = calculer_distribution_scores(
        df_res_if,
        colonne_score="score_anomalie",
        colonne_verite_terrain="anomalie_reelle",
    )

    # 3. One-Class SVM
    df_res_svm, _ = executer_modele_ocsvm(
        df_train_ml, df_test_ml, colonnes_features, seuil=seuil
    )
    metriques_svm = evaluer_modele(
        df_res_svm,
        colonne_verite_terrain="anomalie_reelle",
        colonne_pred="prediction_ml",
        nom_modele="One-Class SVM",
        verbose=False,
    )
    dist_svm = calculer_distribution_scores(
        df_res_svm,
        colonne_score="score_anomalie",
        colonne_verite_terrain="anomalie_reelle",
    )

    return {
        "metrics": [metriques_baseline, metriques_if, metriques_svm],
        "scores_distribution": {
            "Baseline": dist_baseline,
            "Isolation Forest": dist_if,
            "One-Class SVM": dist_svm,
        },
        "seuil": float(seuil),
        "colonnes_features": colonnes_features,
    }


def analyser_erreurs(df_resultats, colonne_verite="anomalie_reelle"):
    """
    Isole les lignes où le modèle s'est trompé pour analyse métier.
    """
    faux_positifs = df_resultats[
        (df_resultats["prediction_ml"] == 1) & (df_resultats[colonne_verite] == 0)
    ]
    faux_negatifs = df_resultats[
        (df_resultats["prediction_ml"] == 0) & (df_resultats[colonne_verite] == 1)
    ]

    print("\nAnalyse des erreurs :")
    print(f"- Nombre de Faux Positifs à analyser : {len(faux_positifs)}")
    print(f"- Nombre de Faux Négatifs (Dangers ratés) : {len(faux_negatifs)}")

    return faux_positifs, faux_negatifs