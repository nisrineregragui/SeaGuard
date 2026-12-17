# SeaGuard — Streaming AIS au Pirée

## Démarrage Windows

1. Extraire toute l’archive dans un nouveau dossier. Python 3.13 64 bits est la version testée.
2. Lancer Demarrer-SeaGuard.bat. La première installation utilise Internet et crée un environnement .venv local. PyTorch peut prendre plusieurs minutes à télécharger.
3. Choisir D pour la démo sur les données du 10 décembre 2019 ou L pour le direct. En direct, saisir la clé [AISStream](https://aisstream.io/) à l’invite masquée. Elle reste dans le processus Python. Si AISSTREAM_API_KEY est déjà définie, le programme la lit directement.
4. Ouvrir [la démo](http://127.0.0.1:8000/dashboard/#demo) ou [le direct](http://127.0.0.1:8000/dashboard/#live). Le menu Data Source permet de changer de mode. Les fonds de carte nécessitent Internet.
5. Arrêter le serveur avec Ctrl+C. Fermer le dernier onglet de streaming efface les historiques en mémoire et coupe le flux.

Le tableau de bord est compilé dans frontend/dist. Node.js est nécessaire uniquement pour modifier le frontend. Pour reconstruire, exécuter npm ci puis npm run build depuis frontend.

## Depuis un environnement Python activé

Exécuter depuis le dossier contenant demarrer.py.

    python -m pip install -r requirements-live.txt
    python -m unittest test_stream -v
    python demarrer.py
    python demarrer.py --live

Les deux dernières lignes sont deux options distinctes. Utiliser une seule instance locale. Les routes WebSocket sont /api/stream/demo et /api/stream/live.

## Lecture du tableau de bord

La démo lit shard_98, avec une heure d’historique initial et une progression de 30 secondes toutes les deux secondes environ. Elle utilise les variables déjà calculées du Parquet. Les horodatages sont en UTC. La carte montre les cinq dernières minutes et les alertes récentes.

Le direct reçoit les positions et les types AIS, associés par MMSI. Le serveur envoie un état toutes les cinq secondes. Les doublons et les positions hors ordre ou invalides sont ignorés. Une interruption supérieure à 120 secondes relance la collecte du navire. Le type expire après six heures. Un navire sans type reconnu reste visible et bénéficie des contrôles physiques. Les collisions utilisent le détecteur existant.

Le statut AI indique le nombre de navires avec une fenêtre évaluée. Il faut au moins 30 minutes continues, un type couvert, une météo disponible, une couverture géographique suffisante et une fiabilité moyenne de 0,40. Les scores sont recalculés après au moins 30 secondes de nouvelles observations. Le modèle conserve ses poids, son schéma vérifié au chargement, la normalisation par classe et les seuils existants. Chaque fenêtre utilise 60 pas de 30 secondes et 41 variables. La fréquence de recalcul diffère du pas batch de 30 observations. Les scores sont expérimentaux et ne doivent pas servir seuls à la navigation.

## Périmètre de validation

Les deux fichiers [NaviSight](https://github.com/Korunil/navisight/tree/main/data/processed/year%3D2019/month%3D12) se trouvent dans data. Ils couvrent une partie du corpus. Le code déduit les correspondances non ambiguës du couple shiptype et vessel_superclass_id. Les codes 71 et 72 conservent ainsi la cohorte 7 pour le modèle et le libellé Cargo sur la carte. Les codes absents ne reçoivent aucun score IA.

Les variables de mouvement, de qualité et de phase utilisent les fonctions de SeaGuard. La phase de départ reste à zéro comme en simulation. Les distances et relèvements sont estimés au point de référence le plus proche, dans la limite de 1 mille marin. Le masque terrestre utilise Natural Earth, avec priorité au relevé historique à moins de 0,05 mille. Ces approximations sont sensibles près des quais.

La météo [Open-Meteo](https://open-meteo.com/en/docs) est régionale, centrée sur 37,88 N et 23,60 E. Actualisation toutes les dix minutes, expiration à trente minutes. Conversion vers K, Pa, m/s et mètres. Les rafales servent d’approximation de gust_factor. Une météo manquante suspend l’IA sur les fenêtres concernées. Aucune météo de 2019 ne remplace une mesure en direct.

Les tests comparent les tenseurs et scores sur une fenêtre historique déjà enrichie, vérifient les messages bruts locaux, les entrées manquantes, les ruptures et les WebSockets avec un fournisseur simulé. Ils ne mesurent pas la précision du modèle sur le trafic actuel. La couverture réelle du [flux AISStream](https://aisstream.io/documentation), les unités et la dérive des scores doivent être validées sur une collecte réelle avant utilisation opérationnelle.
