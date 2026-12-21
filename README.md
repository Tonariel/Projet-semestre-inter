# VigieHome — Projet 2 : Détection de comportements anormaux

Système de surveillance non intrusif pour maison intelligente (capteurs CASAS Aruba)
permettant de détecter des comportements inhabituels, comparer plusieurs approches IA
(`Baseline`, `Isolation Forest`, `One-Class SVM`) et notifier automatiquement les
proches aidants.

## 1. Installation des dépendances

```powershell
pip install -r requirements.txt
```

> **Note (Starlette 1.0+)** : si `fastapi.testclient.TestClient` demande `httpx2`,
> exécutez également `pip install httpx2`.

## 2. Lancer les tests

```powershell
pytest
```

(ou `python -m pytest -v`)

## 3. Configuration des notifications SMTP

L'envoi de courriels utilise SMTP. Configurez ces variables d'environnement sans
jamais enregistrer d'identifiants dans le dépôt :

- `VIGIEHOME_SMTP_HOST` et `VIGIEHOME_SMTP_FROM` (obligatoires)
- `VIGIEHOME_SMTP_PORT` (`587` par défaut)
- `VIGIEHOME_SMTP_USERNAME` et `VIGIEHOME_SMTP_PASSWORD` (si requis)
- `VIGIEHOME_SMTP_STARTTLS` (`true` par défaut ; mettre `false` pour un serveur SMTP local de test)

Exemple sous PowerShell :

```powershell
$env:VIGIEHOME_SMTP_HOST = "smtp.example.com"
$env:VIGIEHOME_SMTP_PORT = "587"
$env:VIGIEHOME_SMTP_FROM = "vigiehome@example.com"
$env:VIGIEHOME_SMTP_USERNAME = "vigiehome@example.com"
$env:VIGIEHOME_SMTP_PASSWORD = "votre_mot_de_passe"
$env:VIGIEHOME_SMTP_STARTTLS = "true"
```

Les canaux `sms` et `push` sont enregistrés en statut `echec` explicite tant qu'aucun
fournisseur externe n'est configuré. Un échec SMTP n'annule jamais l'enregistrement de
l'alerte en base de données.

## 4. Démarrer l'API et ouvrir le tableau de bord

Placez le dataset CASAS Aruba dans `Data/aruba.txt`, puis lancez le serveur FastAPI :

```powershell
uvicorn api:app --app-dir Sources --reload
```

L'API écoute par défaut sur `http://127.0.0.1:8000` (documentation interactive Swagger
sur `http://127.0.0.1:8000/docs`).

Ouvrez ensuite `Sources/dashboard.html` dans votre navigateur, vérifiez l'URL de l'API
(`http://127.0.0.1:8000` ou `http://localhost:8000`) et cliquez sur **Connecter**.

## 5. Scénarios d'anomalies et pipeline CLI

Les **5 scénarios** retenus (alignés sur `execute_Baseline` dans `Sources/ML.py`) sont :

| Scénario | Sévérité par défaut | Règle baseline |
|---|---|---|
| `inactivite_prolongee` | `eleve` | Inactivité > 4 h en journée (`8 h – 21 h`) |
| `sortie_inhabituelle` | `eleve` | Ouverture de la porte d'entrée (`D001`) entre `1 h` et `5 h` |
| `activite_nocturne` | `moyen` | Activité élevée (`niveau_activite > 10`) entre `2 h` et `5 h` |
| `routine_repas_absente` | `moyen` | Aucun passage en `Cuisine` depuis > 8 h (`11 h – 21 h`) |
| `activite_excessive` | `faible` | Activité dépassant `Q3 + 1.5 × IQR` pour la pièce |

Pour exécuter le pipeline complet en ligne de commande (`traitement.py -> ML.py -> alertes.py`) :

```powershell
python Sources/main.py --personne-id 1
```
