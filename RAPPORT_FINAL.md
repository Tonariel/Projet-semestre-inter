# Rapport final — Point 18

## 1. Architecture et choix techniques

VigieHome est un prototype de détection de comportements inhabituels dans un habitat instrumenté. L’architecture suit une chaîne de traitement en plusieurs étapes :

1. Acquisition CASAS Aruba : les événements de capteurs sont lus depuis `Data/aruba.txt` lorsqu’un jeu de données local est disponible.
2. Fenêtrage temporel : les événements sont regroupés dans des fenêtres régulières afin de produire des variables agrégées : niveau d’activité, nombre de capteurs actifs, pièce dominante, durée d’inactivité et durée de fenêtre.
3. Préparation des variables ML : les variables numériques sont conservées, des variables temporelles sont ajoutées (`heure`, `jour_semaine`, `heure_sin`, `heure_cos`) et `piece_dominante` est encodée par one-hot encoding. Les colonnes de test sont alignées sur celles de l’entraînement afin d’éviter toute fuite ou incompatibilité.
4. Détection : trois approches sont comparées sur le même découpage chronologique :
   - une Baseline à base de règles métier et d’IQR ;
   - une Isolation Forest, adaptée à la détection non supervisée de points atypiques ;
   - un One-Class SVM, entraîné sur les comportements considérés comme normaux.
5. Score et décision : les modèles ML produisent un score d’anomalie continu. Ce score est normalisé entre 0 et 1 par Min-Max à partir de `df_train`, puis la décision est calculée par `score_anomalie >= seuil`.
6. API : FastAPI expose les fonctionnalités de supervision et les métriques du modèle. SQLAlchemy assure la persistance des personnes surveillées, alertes, notifications et statuts.
7. Interface : `Sources/dashboard.html` fournit un dashboard web avec visualisation SVG de l’habitat, alertes, historique, distribution des scores et slider de seuil de 0.00 à 1.00.

Le fenêtrage permet de réduire le bruit des événements élémentaires et de raisonner sur des comportements. La séparation train/test est chronologique : les premières fenêtres servent à représenter le comportement normal et les fenêtres suivantes servent à l’évaluation. Cette stratégie évite de mélanger le futur avec le passé.

## 2. Comparatif quantitatif

Les résultats ci-dessous ont été obtenus par `comparer_modeles(df, seuil=0.50, ratio_train=0.7, seed=42)`.

> Important — provenance des chiffres : le dépôt ne contient actuellement pas de fichier Aruba réel dans `data/` (`data/.gitkeep` uniquement). Ces résultats proviennent donc du dataset synthétique reproductible de 10 jours présent dans `tests/test_ml_evaluation.py`. Ils valident le pipeline et le format des métriques, mais ne doivent pas être interprétés comme une mesure définitive sur CASAS Aruba réel.

| Modèle | Précision | Rappel | F1 | Faux positifs/jour | Délai moyen |
|---|---:|---:|---:|---:|---:|
| Baseline | 1.0000 | 1.0000 | 1.0000 | 0.00 | 0.0 min |
| Isolation Forest | 0.1343 | 0.6429 | 0.2222 | 29.00 | 15.0 min |
| One-Class SVM | 0.1220 | 0.3571 | 0.1818 | 18.00 | 0.0 min |

Les métriques sont calculées avec `evaluer_modele()` :

- précision : proportion des alertes qui correspondent à une anomalie réelle ;
- rappel : proportion des anomalies réelles détectées ;
- F1 : compromis entre précision et rappel ;
- faux positifs/jour : nombre de fausses alertes rapporté à la durée évaluée ;
- délai de détection : délai moyen entre le début d’un épisode réel et sa première détection.

La Baseline obtient ici le meilleur résultat car les anomalies synthétiques sont injectées selon les mêmes règles métier que celles utilisées par la Baseline. Ce résultat est donc attendu et ne constitue pas une preuve que la Baseline sera supérieure sur des données réelles ou sur des anomalies inconnues.

## 3. Justification du seuil de décision

Le seuil agit sur le score normalisé :

```text
prediction_ml = (score_anomalie >= seuil).astype(int)
```

Le score est calibré sur l’étendue observée dans `df_train`, puis écrêté dans `[0, 1]`. Cela rend le slider du dashboard interprétable et permet de comparer les réglages entre les modèles.

Une recherche de seuils entre 0.30 et 0.90 par pas de 0.05 a été réalisée pour Isolation Forest sur le même jeu synthétique :

| Seuil | Précision | Rappel | F1 | Faux positifs/jour | Délai |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.1273 | 1.0000 | 0.2258 | 48.00 | 0.0 min |
| 0.45 | 0.1566 | 0.9286 | 0.2680 | 35.00 | 0.0 min |
| 0.50 | 0.1343 | 0.6429 | 0.2222 | 29.00 | 15.0 min |
| 0.60 | 0.0714 | 0.1429 | 0.0952 | 13.00 | 60.0 min |
| 0.90 | 0.0000 | 0.0000 | 0.0000 | 0.00 | N/A |

Le seuil `0.50` est conservé comme valeur par défaut du prototype : il constitue un compromis simple entre sensibilité et réduction des fausses alertes et correspond à la valeur initiale du dashboard. La fonction `optimiser_seuil()` permet toutefois de choisir automatiquement le seuil maximisant le F1, avec les faux positifs par jour comme critère secondaire.

En production, le seuil devrait être choisi avec un objectif métier explicite. Par exemple, si le nombre de fausses alertes est prioritaire, un seuil proche de `0.60` ou plus peut être retenu, au prix d’un rappel plus faible. Ces valeurs devront être recalculées sur un jeu Aruba représentatif et validées avec les utilisateurs.

## 4. Justification des cinq scénarios d’anomalies

Les cinq scénarios ont été retenus car ils correspondent à des changements de routine observables par les capteurs et potentiellement importants pour un proche aidant :

| Scénario | Justification | Règle Baseline |
|---|---|---|
| `inactivite_prolongee` | Peut signaler une chute, un malaise ou une rupture de routine. | Inactivité supérieure à 4 h en journée, entre 8 h et 21 h. |
| `activite_nocturne` | Une activité inhabituelle la nuit peut indiquer une désorientation ou une perturbation du sommeil. | Niveau d’activité supérieur à 10 entre 2 h et 5 h. |
| `sortie_inhabituelle` | Une ouverture nocturne de la porte peut représenter une sortie non prévue ou un risque de désorientation. | Ouverture de `D001` entre 1 h et 5 h. |
| `activite_excessive` | Un volume d’activité inhabituel par rapport à la pièce peut signaler une agitation ou un comportement différent. | Valeur supérieure à `Q3 + 1.5 × IQR` pour la pièce. |
| `routine_repas_absente` | L’absence de passage en cuisine peut signaler un changement d’habitude ou une difficulté à réaliser les activités quotidiennes. | Aucun passage en cuisine depuis plus de 8 h dans la plage prévue. |

Ces règles servent de référence interprétable et permettent aussi de créer une vérité terrain synthétique pour tester les modèles non supervisés.

## 5. Limites

- Le système est un prototype de supervision, pas un dispositif médical et pas un outil de diagnostic.
- Les résultats quantitatifs présentés sont obtenus sur un jeu synthétique ; ils ne remplacent pas une validation sur un jeu CASAS Aruba réel, diversifié et correctement annoté.
- La qualité des modèles dépend fortement des capteurs disponibles, du fenêtrage, de la qualité des horodatages et de la représentativité de la période d’entraînement.
- Les modèles ML sont entraînés principalement sur des comportements considérés comme normaux. Un changement légitime de routine peut donc être signalé à tort.
- Les scores Min-Max dépendent de la distribution du jeu d’entraînement. Un nouveau logement ou un changement de capteurs peut nécessiter une recalibration.
- Le canal courriel est prévu dans l’architecture, mais nécessite une configuration SMTP. Les canaux SMS et push ne sont pas branchés à un fournisseur externe et restent explicitement en échec tant qu’aucun service n’est configuré.
- La détection est évaluée sur des fenêtres et non sur une compréhension complète du contexte de vie de la personne.
- Les endpoints de métriques et de distribution sont adaptés à la démonstration ; un déploiement réel nécessiterait une gestion persistante du modèle, du dataset évalué, de la version et du seuil.

## 6. Perspectives

1. Évaluer le pipeline sur le fichier CASAS Aruba réel et documenter plusieurs découpages temporels.
2. Ajouter des annotations humaines ou une validation par des professionnels et proches aidants.
3. Optimiser le seuil selon une contrainte métier explicite, par exemple un maximum de faux positifs par jour.
4. Conserver les modèles, scalers, paramètres, seuils et versions de données pour garantir la reproductibilité.
5. Ajouter des tests de non-régression sur les métriques et sur les cas de dérive de distribution.
6. Compléter les notifications SMS et push via des fournisseurs configurables.
7. Ajouter une authentification, une gestion des rôles et une sécurisation des données sensibles.
8. Améliorer le regroupement temporel des alertes afin d’éviter plusieurs notifications pour un même épisode.
9. Étudier une calibration plus robuste des scores, par exemple à partir de quantiles ou d’un jeu de validation séparé.
10. Mesurer la latence de bout en bout entre l’événement capteur, la fenêtre calculée, la décision et la notification.

## 7. Reproductibilité

Depuis la racine du dépôt, avec Python installé :

```powershell
python -m pytest tests/test_ml_evaluation.py -v
```

Pour obtenir directement les trois lignes de comparaison :

```python
from ML import comparer_modeles

resultats = comparer_modeles(df_fenetres, seuil=0.50, ratio_train=0.70, seed=42)
print(resultats["metrics"])
```

Le seuil peut être recherché avec :

```python
from ML import optimiser_seuil

optimisation = optimiser_seuil(df_resultats)
print(optimisation["meilleur_seuil"])
print(optimisation["meilleures_metriques"])
```
