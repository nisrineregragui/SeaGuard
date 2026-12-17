# SeaGuard — prévisions à plusieurs horizons

Cette mise à jour concerne Live AIS et Stream demo. Elle complète PREVISIONS-ML.md. Après arrêt du serveur précédent, lancer python demarrer.py --live depuis la racine et actualiser la page avec Ctrl + F5. La clé se place dans .env, sous la forme AISSTREAM_API_KEY= suivie de la valeur. Le fichier personnel est exclu du ZIP.

## Comparer les projections

Dans Trajectory Forecast choisir 5, 10, 15 ou 30 min, puis cocher Compare experimental ML. Le turquoise représente une vitesse et un cap constants. Le violet représente un modèle ExtraTrees distinct pour chaque horizon. Chaque modèle estime dix déplacements dans le repère du navire. La durée est comptée depuis la dernière position reçue. Une perte de signal limite la projection à cinq minutes et suspend les prévisions ML. Les tracés ne tiennent pas compte du littoral. Ils ne constituent pas des routes à suivre.

## Résultats sur les deux partitions NaviSight

Erreur finale en mètres, évaluée avec cinq plis séparés par navire. Chaque observation de test est évaluée par un modèle entraîné sur d’autres navires. Les modèles livrés sont ensuite réentraînés sur toutes les fenêtres admissibles. Les fenêtres se chevauchent. Les navires très représentés pèsent davantage dans la moyenne. La sélection des fenêtres impose une série future complète sans intervalle supérieur à 45 s, donc le sous-ensemble diffère par horizon. Les références sont interpolées. Le résultat à 5 minutes diffère de la première expérience qui utilisait un partage unique. Les chiffres ne mesurent ni les collisions évitées ni le taux de fausses alertes.

| Durée | Navires | Fenêtres | Moyenne constante | Moyenne ML | Médiane constante | Médiane ML |
|---|---:|---:|---:|---:|---:|---:|
| 5 min | 21 | 17 312 | 319,1 | 320,1 | 198,8 | 215,4 |
| 10 min | 19 | 11 512 | 886,1 | 906,4 | 657,1 | 711,4 |
| 15 min | 19 | 7 830 | 1 563,9 | 1 615,1 | 1 247,4 | 1 400,1 |
| 30 min | 13 | 2 818 | 4 810,8 | 4 892,9 | 4 276,2 | 4 492,3 |

Les quatre modèles longs sont réservés à la comparaison en raison de ces résultats. Les alertes conservent le CPA physique jusqu’à 30 min et le ML complémentaire à 3 min. Aucun préavis minimal n’est garanti.

## Lire Collision risks

Les colonnes 3, 5, 15 et 30 min répartissent les alertes actives par tranches exclusives. Elles utilisent la première échéance entre le rapprochement maximal et l’entrée prévue à 0,5 mille nautique, ou zéro pour la proximité immédiate. La vitesse relative radiale est affichée en nœuds. À gravité identique, les situations à examiner en priorité comprennent les rapprochements de passagers ou de navires-citernes, les entrées sous 5 min et les dépassements du temps renseigné. Ce sont des choix expérimentaux de tri. Aucune alerte physique n’est supprimée.

L’entrée à 0,5 mille est calculée à vitesse et cap constants. Ce rayon reprend un seuil du logiciel et ne garantit aucune distance sûre. Un profil ne doit provenir que de données vérifiées pour le navire et ses conditions. Le fichier configs/maneuver_profiles.json est initialement vide. Chaque objet du tableau profiles accepte les champs suivants.

- mmsi, identifiant AIS sous forme de chaîne
- shiptype, code AIS numérique exact
- min_kn et max_kn, bornes de vitesse en nœuds, borne haute exclue
- reaction_min et maneuver_min, délais en minutes
- source, référence documentaire obligatoire

Après modification redémarrer le serveur. En direct uniquement, les profils concordants sont sélectionnés selon le MMSI, le code AIS et la vitesse. En cas de chevauchement, le délai le plus long est retenu. Si les deux profils sont disponibles, la marge expérimentale soustrait le plus grand des deux délais au temps avant entrée. Les profils ne décrivent pas les conditions réelles en continu. Aucun délai de manœuvre ne peut être déduit du seul type AIS. L’outil ne commande aucune manœuvre. L’AIS seul ne permet pas de valider une décision d’évitement.

## Reproduction

Pour réentraîner, installer scikit-learn 1.8.0 puis exécuter python train_horizons.py. models/horizons.json contient dans l’ordre la moyenne, la médiane, le 90e percentile et la moyenne à poids égal par navire. En exploitation, seule la pile existante est nécessaire.

    python -m unittest test_horizons test_stream test_trajectory -v
    node frontend/test-forecast.mjs
