# Prévisions de trajectoire et rapprochements

Les modes Stream demo et Live utilisent un second modèle indépendant du Transformer de détection d’anomalies. Le réseau de transmission AIS et le modèle existant restent inchangés.

Le modèle ExtraTrees apprend la correction du déplacement à vitesse et cap constants dans le repère du navire. Les entrées proviennent des observations passées de vitesse, de cap et de déplacement à environ 15, 30 et 60 secondes. Le modèle estime des positions toutes les 30 secondes. Le tracé violet est limité à 180 secondes après la dernière mesure. Le tracé turquoise est une extrapolation classique et reste utilisé à 5 minutes. Le tracé orange signale une perte de données. Les prévisions ne sont jamais réinjectées dans les historiques.

Le modèle exige une position récente (30 s maximum), au moins 60 s d’historique, des intervalles courts, une vitesse comprise entre 1 et 35 nœuds et une position dans le secteur du Pirée. Les prévisions ne tiennent pas compte des obstacles ni des intentions du pilote.

Le bouton ML close approaches ouvre la liste des rencontres. Une alerte complémentaire signale un rapprochement prévu à 0,5 mille marin ou moins si la distance diminue d’au moins 0,01 mille. La distance minimale est calculée sur les segments synchronisés, jusqu’à 3 minutes après le dernier relevé. Une seule trajectoire ML suffit si l’autre position est récente. Le détecteur physique à 30 minutes reste actif séparément. Pour une même paire, l’interface conserve le niveau le plus élevé puis le délai le plus court et indique les deux estimations. Ces seuils sont expérimentaux. Une absence d’alerte ne garantit aucune sécurité. Aucune manœuvre ni route d’évitement n’est générée.

## Validation locale

Les deux partitions NaviSight donnent 15 928 fenêtres de formation sur 15 navires et 1 384 fenêtres de comparaison sur 6 autres navires. Les fenêtres se chevauchent. Les positions futures de référence sont interpolées entre observations. Le fichier models/trajectory.json donne pour chaque horizon en secondes la moyenne, la médiane et le 90e percentile de l’erreur en mètres. Le choix de la limite de trois minutes a utilisé cette comparaison. Aucun autre jeu de validation indépendant ni relevé de collisions réelles n’a été utilisé.

À une minute la moyenne passe de 19,0 à 17,1 m. À trois minutes elle passe de 110,0 à 107,6 m, mais la médiane augmente de 57,4 à 62,0 m. À cinq minutes la moyenne passe de 261,4 à 269,2 m. Les gains ne sont donc pas systématiques. Les essais de rapprochement sont synthétiques. Le modèle ne fournit pas une probabilité de collision.

Pour reproduire la formation installer scikit-learn 1.8.0 et lancer python train_trajectory.py depuis la racine. Le modèle livré s’exécute avec NumPy. Les tests utilisent python -m unittest test_stream test_trajectory et node frontend/test-forecast.mjs.
