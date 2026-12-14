# Projet B — Amazon Polarity, échantillon de 30 000 avis

Fichier : `data/processed/projet_B/amazon_reviews_30k.csv` — 1 ligne = 1 avis en anglais. Ne contient AUCUNE information sur l'authenticité des avis.

| Colonne | Type | Rôle | Description | Remarques |
|---|---|---|---|---|
| `label` | entier binaire | CIBLE | Polarité de l'avis : 0 = négatif (1-2 étoiles), 1 = positif (4-5 étoiles) | avis 3 étoiles exclus à la construction du dataset |
| `title` | texte | explicative | Titre de l'avis | à concaténer au contenu |
| `content` | texte | explicative | Corps de l'avis (anglais) | tronqué à environ 1 000 caractères |
