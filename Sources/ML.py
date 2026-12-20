import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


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
    df_eval = df.copy().sort_values('timestamp').reset_index(drop=True)
    df_eval['prediction_baseline'] = 0
    df_eval['type_anomalie_baseline'] = None

    heure = df_eval['timestamp'].dt.hour
    est_le_jour = (heure >= 8) & (heure < 21)

    # 1. Inactivité prolongée (> 4h en journée)
    seuil_inactivite = seuil_inactivite_heures * 3600
    masque_inactivite = (df_eval['inactivite'] > seuil_inactivite) & est_le_jour

    # 2. Activité nocturne (activité élevée entre 2h et 5h)
    masque_nuit = ((heure >= 2) & (heure <= 5)) & (df_eval['niveau_activite'] > 10)

    # 3. Sortie inhabituelle (porte d'entrée entre 1h et 5h)
    masque_sortie = ((heure >= 1) & (heure <= 5)) & (df_eval['piece_dominante'] == 'Porte_Entree')

    # 4. Activité excessive (règle IQR par pièce, hors Inactif)
    masque_excessive = pd.Series(False, index=df_eval.index)
    for piece in df_eval['piece_dominante'].unique():
        if piece == 'Inactif':
            continue
        donnees_piece = df_eval[df_eval['piece_dominante'] == piece]
        Q1 = donnees_piece['niveau_activite'].quantile(0.25)
        Q3 = donnees_piece['niveau_activite'].quantile(0.75)
        IQR = Q3 - Q1
        limite_haute = Q3 + 1.5 * IQR

        masque_excessive = masque_excessive | (
            (df_eval['piece_dominante'] == piece) & (df_eval['niveau_activite'] > limite_haute)
        )

    # 5. Routine de repas absente (aucun passage en Cuisine depuis > 8h, vérifié entre 11h et 21h)
    dernier_passage_cuisine = df_eval['timestamp'].where(df_eval['piece_dominante'] == 'Cuisine').ffill()
    # Si aucun passage en cuisine n'a encore eu lieu depuis le début du dataset, on prend le début de la journée
    debut_journee = df_eval['timestamp'].dt.normalize() + pd.Timedelta(hours=8)
    reference_cuisine = dernier_passage_cuisine.fillna(debut_journee)
    temps_sans_cuisine = (df_eval['timestamp'] - reference_cuisine).dt.total_seconds()

    masque_repas_absent = (
        (heure >= 11)
        & (heure < 21)
        & (temps_sans_cuisine > seuil_sans_repas_heures * 3600)
    )

    # Attribution du type d'anomalie (du moins prioritaire au plus prioritaire)
    df_eval.loc[masque_excessive, 'type_anomalie_baseline'] = 'activite_excessive'
    df_eval.loc[masque_repas_absent, 'type_anomalie_baseline'] = 'routine_repas_absente'
    df_eval.loc[masque_nuit, 'type_anomalie_baseline'] = 'activite_nocturne'
    df_eval.loc[masque_sortie, 'type_anomalie_baseline'] = 'sortie_inhabituelle'
    df_eval.loc[masque_inactivite, 'type_anomalie_baseline'] = 'inactivite_prolongee'

    masque_global = (
        masque_inactivite
        | masque_nuit
        | masque_sortie
        | masque_excessive
        | masque_repas_absent
    )
    df_eval.loc[masque_global, 'prediction_baseline'] = 1

    return df_eval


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


def executer_modele_ocsvm(df_train, df_test, colonnes_features):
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

    # 4. Prédictions
    df_resultats = df_test.copy()
    predictions_brutes = modele_svm.predict(X_test_scaled)
    df_resultats['prediction_ml'] = np.where(predictions_brutes == -1, 1, 0)
    
    # 5. Score d'anomalie continu (inversé pour que les gros scores = anomalie)
    df_resultats['score_anomalie'] = -modele_svm.decision_function(X_test_scaled)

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




def executer_modele_if(df_train, df_test, colonnes_features, contamination=0.01):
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

    # 3. Prédictions sur le jeu de test
    df_resultats = df_test.copy()
    predictions_brutes = modele_if.predict(df_test[colonnes_features])
    
    # Même logique que le SVM : -1 devient 1 (Anomalie), 1 devient 0 (Normal)
    df_resultats['prediction_ml'] = np.where(predictions_brutes == -1, 1, 0)

    # 4. Score d'anomalie continu (inversé pour que plus le score est grand, plus c'est anormal)
    df_resultats['score_anomalie'] = -modele_if.decision_function(df_test[colonnes_features])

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