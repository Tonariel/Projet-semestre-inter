from typing import Optional, Sequence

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


def evaluer_modele(df_eval, colonne_verite_terrain='anomalie_reelle', colonne_pred='prediction_baseline'):
    """
    Compare les prédictions de la baseline avec les vraies anomalies injectées.
    """

    # Extraction des colonnes pour simplifier la lecture
    y_vrai = df_eval[colonne_verite_terrain]
    y_pred = df_eval[colonne_pred]

    # 1. Calcul des métriques statistiques standards
    # zero_division=0 évite les crashs si le modèle ne prédit aucune anomalie
    precision = precision_score(y_vrai, y_pred, zero_division=0)
    rappel = recall_score(y_vrai, y_pred, zero_division=0)
    f1 = f1_score(y_vrai, y_pred, zero_division=0)

    # 2. Extraction des Faux Positifs (fausses alertes) via la matrice de confusion
    # tn (Vrais Négatifs), fp (Faux Positifs), fn (Faux Négatifs), tp (Vrais Positifs)
    tn, fp, fn, tp = confusion_matrix(y_vrai, y_pred, labels=[0, 1]).ravel()

    # 3. Calcul de la métrique métier : Faux Positifs par jour
    # On calcule la durée totale du dataset évalué
    nb_jours = (df_eval['timestamp'].max() - df_eval['timestamp'].min()).days

    # Sécurité au cas où on teste sur un bout de fichier de moins de 24h
    if nb_jours == 0:
        nb_jours = 1 
        
    fp_par_jour = fp / nb_jours
    
    # 4. Affichage propre du rapport pour vos tests en console
    print("\n=== RAPPORT D'ÉVALUATION : BASELINE ===")
    print(f"Précision : {precision:.2f} (Quand l'alarme sonne, est-ce justifié ?)")
    print(f"Rappel    : {rappel:.2f} (Combien de vraies anomalies ont été détectées ?)")
    print(f"F1-Score  : {f1:.2f} (Le compromis global)")
    print("-" * 40)
    print(f"Faux Négatifs (Ratés) : {fn}")
    print(f"Faux Positifs (Total) : {fp}")
    print(f"Faux Positifs / Jour  : {fp_par_jour:.2f}")
    print("=======================================\n")
    
    return precision, rappel, f1, fp_par_jour


def _valider_seuil(seuil: float) -> float:
    """Valide et convertit un seuil de décision normalisé."""
    seuil = float(seuil)
    if not 0.0 <= seuil <= 1.0:
        raise ValueError("Le seuil doit être compris entre 0.0 et 1.0.")
    return seuil


def _normaliser_score_anomalie(scores_train, scores_eval) -> np.ndarray:
    """Normalise les scores d'anomalie sur l'étendue observée à l'entraînement."""
    scores_train = np.asarray(scores_train, dtype=float)
    scores_eval = np.asarray(scores_eval, dtype=float)
    scores_train = np.nan_to_num(scores_train, nan=0.0, posinf=0.0, neginf=0.0)
    scores_eval = np.nan_to_num(scores_eval, nan=0.0, posinf=0.0, neginf=0.0)

    score_min = scores_train.min() if scores_train.size else 0.0
    score_max = scores_train.max() if scores_train.size else 1.0
    etendue = score_max - score_min
    if etendue <= 0:
        return np.zeros(scores_eval.shape, dtype=float)

    return np.clip((scores_eval - score_min) / etendue, 0.0, 1.0)


def evaluer_seuils(
    df_resultats: pd.DataFrame,
    colonne_verite: str = 'anomalie_reelle',
    seuils: Optional[Sequence[float]] = None,
) -> list[dict]:
    """Affiche le F1 et les faux positifs par jour pour plusieurs seuils."""
    if colonne_verite not in df_resultats:
        raise ValueError(f"Colonne de vérité terrain absente : {colonne_verite}")
    if 'score_anomalie' not in df_resultats:
        raise ValueError("La colonne score_anomalie est obligatoire.")
    if 'timestamp' not in df_resultats:
        raise ValueError("La colonne timestamp est obligatoire.")

    seuils = np.arange(0.30, 0.901, 0.05) if seuils is None else seuils
    resultats = []
    y_vrai = df_resultats[colonne_verite]
    for seuil in seuils:
        seuil = _valider_seuil(seuil)
        y_pred = (df_resultats['score_anomalie'] >= seuil).astype(int)
        _, fp, _, _ = confusion_matrix(y_vrai, y_pred, labels=[0, 1]).ravel()
        nb_jours = max(
            1,
            (pd.to_datetime(df_resultats['timestamp']).max()
             - pd.to_datetime(df_resultats['timestamp']).min()).days,
        )
        ligne = {
            'seuil': seuil,
            'f1_score': f1_score(y_vrai, y_pred, zero_division=0),
            'faux_positifs': int(fp),
            'faux_positifs_par_jour': fp / nb_jours,
        }
        resultats.append(ligne)
        print(
            f"Seuil={seuil:.2f} | F1-score={ligne['f1_score']:.2f} | "
            f"Faux positifs/jour={ligne['faux_positifs_par_jour']:.2f}"
        )
    return resultats


def executer_modele_ocsvm(df_train, df_test, colonnes_features, seuil=0.50):
    """
    Entraîne un modèle One-Class SVM sur les données normales
    et détecte les anomalies sur les données de test.
    """
    # 1. Mise à l'échelle obligatoire pour le SVM !
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(df_train[colonnes_features])
    X_test_scaled = scaler.transform(df_test[colonnes_features])

    # 2. Initialisation du One-Class SVM
    # 'nu' est l'équivalent de 'contamination' (le % d'anomalies attendu)
    modele_svm = OneClassSVM(kernel='rbf', gamma='scale', nu=0.01)

    # 3. Entraînement
    modele_svm.fit(X_train_scaled)

    # 4. Score continu, calibré sur les scores du jeu d'entraînement
    df_resultats = df_test.copy()
    score_train = -modele_svm.decision_function(X_train_scaled)
    score_test = -modele_svm.decision_function(X_test_scaled)
    df_resultats['score_anomalie'] = _normaliser_score_anomalie(score_train, score_test)
    seuil = _valider_seuil(seuil)
    df_resultats['prediction_ml'] = (df_resultats['score_anomalie'] >= seuil).astype(int)

    return df_resultats, modele_svm


def comparer_hyperparametres_ocsvm(df_train, df_test, colonnes_features, colonne_verite):
    """
    Teste différentes valeurs de 'nu' pour le One-Class SVM et affiche les performances.
    """
    valeurs_nu = [0.001, 0.01, 0.05, 0.1]
    
    print("=== COMPARAISON DES HYPERPARAMÈTRES (One-Class SVM) ===")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(df_train[colonnes_features])
    X_test_scaled = scaler.transform(df_test[colonnes_features])

    for nu_val in valeurs_nu:
        # On utilise une variante de ta fonction S7 qui accepte le paramètre nu
        modele_svm = OneClassSVM(kernel='rbf', gamma='scale', nu=nu_val)
        
        modele_svm.fit(X_train_scaled)
        predictions = modele_svm.predict(X_test_scaled)
        
        # Conversion -1/1 en 1/0
        y_pred = np.where(predictions == -1, 1, 0)
        y_vrai = df_test[colonne_verite]
        
        # Calcul rapide des Faux Positifs
        tn, fp, fn, tp = confusion_matrix(y_vrai, y_pred, labels=[0, 1]).ravel()
        nb_jours = max(1, (df_test['timestamp'].max() - df_test['timestamp'].min()).days)
        
        print(f"Test avec nu={nu_val} -> F1-Score: {f1_score(y_vrai, y_pred, zero_division=0):.2f} | Faux Positifs/Jour: {fp/nb_jours:.1f}")




def executer_modele_if(df_train, df_test, colonnes_features, contamination=0.01, seuil=0.50):
    """
    Entraîne un modèle Isolation Forest sur les données normales
    et prédit les anomalies sur le jeu de test.
    """
    # 1. Initialisation du modèle
    # n_estimators : nombre d'arbres dans la forêt (100 est un bon standard)
    # contamination : % d'anomalies attendu (l'équivalent du 'nu' du SVM)
    # random_state=42 : garantit que les résultats sont reproductibles à chaque lancement
    modele_if = IsolationForest(n_estimators=100, contamination=contamination, random_state=42)

    # 2. Entraînement uniquement sur les données normales
    modele_if.fit(df_train[colonnes_features])

    # 3. Score continu, calibré sur les scores du jeu d'entraînement
    df_resultats = df_test.copy()
    score_train = -modele_if.decision_function(df_train[colonnes_features])
    score_test = -modele_if.decision_function(df_test[colonnes_features])
    df_resultats['score_anomalie'] = _normaliser_score_anomalie(score_train, score_test)
    seuil = _valider_seuil(seuil)
    df_resultats['prediction_ml'] = (df_resultats['score_anomalie'] >= seuil).astype(int)

    return df_resultats, modele_if





def comparer_hyperparametres_if(df_train, df_test, colonnes_features, colonne_verite='anomalie_reelle'):
    """
    Teste différentes valeurs de 'contamination' pour l'Isolation Forest.
    """
    valeurs_contamination = [0.001, 0.01, 0.05, 0.1]
    
    print("=== COMPARAISON DES HYPERPARAMÈTRES (Isolation Forest) ===")
    for cont in valeurs_contamination:
        df_res, _ = executer_modele_if(df_train, df_test, colonnes_features, contamination=cont)
        
        y_vrai = df_res[colonne_verite]
        y_pred = df_res['prediction_ml']
        
        tn, fp, fn, tp = confusion_matrix(y_vrai, y_pred, labels=[0, 1]).ravel()
        nb_jours = max(1, (df_res['timestamp'].max() - df_res['timestamp'].min()).days)
        f1 = f1_score(y_vrai, y_pred, zero_division=0)
        
        print(f"Test avec contamination={cont} -> F1-Score: {f1:.2f} | Faux Positifs/Jour: {fp/nb_jours:.1f}")



def analyser_erreurs(df_resultats, colonne_verite='anomalie_reelle'):
    """
    Isole les lignes où le modèle s'est trompé pour analyse métier.
    """
    # FAUX POSITIFS : L'IA a crié au loup (prediction = 1), mais c'était normal (verite = 0)
    faux_positifs = df_resultats[(df_resultats['prediction_ml'] == 1) & (df_resultats[colonne_verite] == 0)]
    
    # FAUX NÉGATIFS : L'IA a raté l'accident (prediction = 0), alors que c'était anormal (verite = 1)
    faux_negatifs = df_resultats[(df_resultats['prediction_ml'] == 0) & (df_resultats[colonne_verite] == 1)]
    
    print(f"\nAnalyse des erreurs :")
    print(f"- Nombre de Faux Positifs à analyser : {len(faux_positifs)}")
    print(f"- Nombre de Faux Négatifs (Dangers ratés) : {len(faux_negatifs)}")
    
    # Retourne les tableaux pour que tu puisses les afficher (ex: print(faux_positifs.head()))
    return faux_positifs, faux_negatifs