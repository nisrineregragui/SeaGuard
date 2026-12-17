# SeaGuard • Analytics & reports

Ouvrir le tableau de bord existant et actualiser avec Ctrl + F5. Si le serveur est arrêté, exécuter python demarrer.py --live depuis la racine dans le venv. La démo fonctionne avec python demarrer.py. Aucun changement de clé, de fournisseur, de route ou de format WebSocket.

Dans Analytics & reports, Overview présente la flotte et la variation de sa répartition par vitesse. History conserve les 1 500 derniers événements par source dans le navigateur, uniquement pendant la consultation. Zones permet de dessiner un polygone simple. Les entrées et sorties sont estimées entre deux positions reçues à 120 secondes d’intervalle au maximum. Explain affiche les erreurs de reconstruction par variable. Evaluation présente les expériences hors ligne. What if compare deux routes rectilignes hypothétiques. Settings gère le thème des rapports et l’historique. Print / PDF ouvre la boîte d’impression, choisir Enregistrer au format PDF.

## Méthode

Nouveau benchmark à trois minutes sur les deux partitions NaviSight, graine 73, 15 navires pour apprendre et 6 pour tester. Les 13 913 fenêtres de test se chevauchent et proviennent de seulement six navires. Les erreurs sont pondérées par fenêtre. Les modèles de recherche ne remplacent pas les poids en service. Les contributions SHAP par permutations concernent la correction longitudinale du modèle de comparaison. Le rayon empirique ne garantit aucune couverture. Les essais d’anomalies et de rapprochements sont synthétiques. Les matrices sont ordonnées VN, FP, FN, VP. Les deux rayons excluent les paires déjà à l’intérieur du rayon testé. Aucun essai ne démontre la prévention de collisions réelles.

## Reproduire les évaluations

Dans un environnement séparé, installer requirements-live.txt, scikit-learn==1.8.0 et mlflow==3.18.0. Exécuter depuis la racine les commandes suivantes. Les scripts réécrivent les résultats de recherche. Pour actualiser les tableaux intégrés, reconstruire ensuite le frontend avec npm ci et npm run build dans frontend.

    python evaluate_motion.py
    python evaluate_events.py
    python evaluate_explain.py
    python ops/log_metrics.py
    mlflow ui --backend-store-uri sqlite:///evaluation/mlflow.db --host 127.0.0.1

## Infrastructure facultative

Le moteur Docker doit fonctionner. Ne pas démarrer deux serveurs sur le port 8000. Le profil analytics consomme le WebSocket existant en démo par défaut. Il archive les instantanés dans PostGIS et MinIO, alimente Redis et Prometheus via Kafka et agrège par minute dans Spark. Grafana local sur le port 3000 a une source Prometheus. Consulter sg_active_vessels, sg_pairs et sg_last_ingest_seconds dans Explore. Les données archivées persistent dans des volumes locaux. Cette configuration est prévue pour des essais locaux et son exécution reste à valider.

Définir une seule fois trois mots de passe distincts et aléatoires dans le fichier .env local sous les noms DB_PASS, OBJECT_PASS et GRAFANA_PASS, au moins 24 caractères chacun. Ne jamais publier ce fichier. SOURCE=live active la collecte réelle uniquement si souhaitée. Les identifiants doivent être conservés pour réutiliser les volumes.

    docker compose --profile analytics up --build
    docker compose --profile analytics down

Sur Windows, si le dossier Python interne est nommé SeaGuard avec des majuscules, utiliser le ZIP extrait dans un dossier neuf pour construire l’image Linux. Le démarrage local habituel reste indépendant de Docker.
