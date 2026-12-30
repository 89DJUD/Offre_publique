"""Étape 3 — Retrouver les passages les plus proches de la question."""
from __future__ import annotations

from dataclasses import dataclass, replace

from indexing import encoder_question
from support.outils import charger_config


def rechercher_dense(question: str, connexion, n: int, ao_reference: str | None = None) -> list[Resultat]:
    """Renvoie les n passages les plus proches de la question, du plus proche au moins proche.

    encoder_question(question) donne le vecteur de la question.
    lire_scores(connexion, vecteur, ao_reference) donne tous les passages avec leur
    similarité cosinus dans l'attribut score, sans ordre particulier.
    """
    vecteur = encoder_question(question)
    resultats = lire_scores(connexion, vecteur, ao_reference)
    return sorted(resultats, key=lambda r: r.score, reverse=True)[:n]


# La suite est fournie.

@dataclass
class Resultat:
    """Un passage trouvé, avec son score."""

    chunk_id: str
    texte: str
    fichier: str
    pages: list[int]
    version: int
    section: str
    type_document: str
    ao_reference: str
    score: float


COLONNES = "id, texte, fichier, pages, version, section, type_document, ao_reference"


def _resultats(lignes) -> list[Resultat]:
    return [Resultat(r[0], r[1], r[2], list(r[3]), r[4], r[5], r[6], r[7], float(r[8])) for r in lignes]


def lire_scores(connexion, vecteur, ao_reference: str | None = None) -> list[Resultat]:
    """Tous les passages, avec score = similarité cosinus avec le vecteur (sans tri).

    pgvector calcule la distance cosinus avec <=>. La similarité vaut 1 - distance.
    """
    filtre = "WHERE ao_reference = %(ao)s" if ao_reference else ""
    lignes = connexion.execute(
        f"SELECT {COLONNES}, 1 - (embedding <=> %(v)s) AS score FROM chunks {filtre}",
        {"v": vecteur, "ao": ao_reference},
    ).fetchall()
    return _resultats(lignes)


def rechercher_plein_texte(question: str, connexion, n: int, ao_reference: str | None = None) -> list[Resultat]:
    """Classe les passages selon les mots de la question (recherche plein texte de PostgreSQL)."""
    # Les mots de la question sont reliés par OU : un passage n'a pas besoin de tous les contenir.
    filtre = "AND ao_reference = %(ao)s" if ao_reference else ""
    lignes = connexion.execute(
        f"""WITH q AS (
                SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS requete
                FROM unnest(to_tsvector('french', %(q)s))
            )
            SELECT {COLONNES}, ts_rank_cd(tsv, q.requete, 1) AS score
            FROM chunks, q
            WHERE q.requete IS NOT NULL AND tsv @@ q.requete {filtre}
            ORDER BY score DESC
            LIMIT %(n)s""",
        {"q": question, "n": n, "ao": ao_reference},
    ).fetchall()
    return _resultats(lignes)


def fusion_rrf(classements: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fusionne plusieurs classements d'identifiants : score = somme de 1 / (k + rang)."""
    scores: dict[str, float] = {}
    for classement in classements:
        for rang, identifiant in enumerate(classement, start=1):
            scores[identifiant] = scores.get(identifiant, 0.0) + 1.0 / (k + rang)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def rechercher(question: str, connexion, methode: str | None = None, top_k: int | None = None,
               ao_reference: str | None = None) -> list[Resultat]:
    """Point d'entrée unique : applique la méthode choisie (par défaut celle de config.yaml)."""
    cfg = charger_config()["recherche"]
    methode = methode or cfg["methode"]
    top_k = top_k or cfg["top_k"]
    n = cfg["candidats_par_methode"]

    if methode == "dense":
        return rechercher_dense(question, connexion, top_k, ao_reference)
    if methode == "plein_texte":
        return rechercher_plein_texte(question, connexion, top_k, ao_reference)
    if methode != "hybride":
        raise ValueError(f"Méthode inconnue : {methode}")

    dense = rechercher_dense(question, connexion, n, ao_reference)
    texte = rechercher_plein_texte(question, connexion, n, ao_reference)
    par_id = {r.chunk_id: r for r in dense + texte}
    fusion = fusion_rrf([[r.chunk_id for r in dense], [r.chunk_id for r in texte]], cfg["rrf_k"])
    return [replace(par_id[identifiant], score=score) for identifiant, score in fusion[:top_k]]
