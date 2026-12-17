# SeaGuard

Surveillance AIS, détection d’anomalies et analyse de rapprochements. Prototype expérimental.

## Installation après clonage

Python 3.13 et Node.js sont nécessaires. Les données ne sont pas versionnées. Restaurer le dossier data du projet local avec shard_98.parquet, shard_99.parquet et geography/land/ne_10m_land.*. Les fichiers Parquet proviennent du [dépôt NaviSight](https://github.com/Korunil/navisight/tree/main/data/processed). La carte terrestre est fournie par Natural Earth.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-live.txt
    cd frontend
    npm ci
    npm run build
    cd ..
    .\.venv\Scripts\python.exe demarrer.py

Ouvrir http://127.0.0.1:8000/dashboard/#demo. Pour le direct, copier .env.example vers .env uniquement si ce fichier est absent, renseigner la clé localement et relancer avec --live. Les identifiants doivent rester privés.

Voir ANALYTICS.md, HORIZONS.md et PREVISIONS-ML.md pour les essais et les limites.
