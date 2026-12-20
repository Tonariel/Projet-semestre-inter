# Projet-semestre-inter

## Alertes et notifications

Le moteur qui produit une prédiction peut la transmettre à `POST /alerts` avec
`personne_surveillee_id`, `type_anomalie`, `score_anomalie` et, si disponibles,
`debut` et `duree_estimee`. La route enregistre l'alerte, la relie à la personne
surveillée, puis notifie ses proches. Une alerte active du même type pour la
même personne n'est pas recréée et ne déclenche pas de nouvel envoi.

Les sévérités par défaut sont définies dans `Sources/gestion/alertes.py` :
inactivité prolongée et sortie inhabituelle sont élevées, routine de repas
absente, activité nocturne et séjour inhabituel sont moyennes, et activité
excessive est faible. La sévérité peut être fournie explicitement à l'API
(`faible`, `moyen` ou `eleve`).

L'envoi par courriel utilise SMTP. Configurez ces variables d'environnement
sans enregistrer les identifiants dans le dépôt :

- `VIGIEHOME_SMTP_HOST` et `VIGIEHOME_SMTP_FROM` (obligatoires)
- `VIGIEHOME_SMTP_PORT` (587 par défaut)
- `VIGIEHOME_SMTP_USERNAME` et `VIGIEHOME_SMTP_PASSWORD` (si requis)
- `VIGIEHOME_SMTP_STARTTLS` (`true` par défaut; mettre `false` pour un SMTP local de test)

Les notifications SMS et push sont enregistrées comme échecs explicites tant
qu'un fournisseur n'est pas configuré. Un échec SMTP n'efface pas l'alerte :
son statut de notification est `echec` et le détail est renvoyé par `POST /alerts`.

Les tests unitaires et d'intégration se lancent avec :

```powershell
python -m unittest discover -s tests
```
