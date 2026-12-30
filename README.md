# Assistant RAG pour l'analyse d'un appel d'offres

Réalisé par **Rabab BELYA**, élève ingénieure à l'EMI (Rabat), département MIS, 2026-2027.
TP 3 proposé par le Prof. LAMRANI ALAOUI, qui a fourni la structure du projet.

L'assistant répond aux questions sur l'appel d'offres 02/F/2023 (hébergement et infogérance) à partir de quatre PDF. Il cite le fichier et la page, tient compte du document le plus récent et signale les informations absentes.

## Fonctionnement

1. Les PDF sont lus directement ou par OCR, puis découpés en 52 passages.
2. Le modèle multilingual-e5-small encode chaque passage en un vecteur de 384 valeurs, enregistré dans PostgreSQL avec pgvector.
3. Une recherche hybride (vecteurs et plein texte) sélectionne cinq passages au plus.
4. Qwen 3.5 4B, exécuté en local avec Ollama, rédige la réponse et cite ses sources.

## Travail réalisé

| Fichier | Contenu |
|---|---|
| `indexing.py` | `encoder_documents` : encodage des passages |
| `retrieval.py` | `rechercher_dense` : recherche par similarité cosinus |
| `generation.py` | `construire_prompt` : messages envoyés au modèle |
| `evaluation.py` | `rang_premiere_bonne_source` : rang de la première bonne source |
| `support/app.py` | Interface Streamlit |

## Lancement

Installez Docker Desktop et Ollama, puis démarrez-les. Copiez `.env.example` en `.env` et remplacez les valeurs. Lancez ensuite :

```
ollama pull qwen3.5:4b
docker compose up --build --wait
```

Ouvrez http://localhost:8501. Sans carte graphique, une réponse prend une à deux minutes.

## Résultats

Scores de recherche sur 14 questions (`docker compose exec api python support/verifier.py evaluation`) :

| Méthode | Hit@1 | Hit@5 | MRR@5 |
|---|---|---|---|
| Dense | 0,86 | 0,93 | 0,88 |
| Plein texte | 0,50 | 0,86 | 0,64 |
| Hybride | 0,79 | 0,93 | 0,84 |

- **Q01, report de date :** l'assistant répond 28 février 2024 à 10 h 30 et cite l'éclaircissement n° 1, page 1. Il cite aussi trois passages du règlement qui ne justifient pas cette date.
- **Q15, information absente :** l'assistant signale que le niveau de disponibilité n'est pas dans les extraits.
