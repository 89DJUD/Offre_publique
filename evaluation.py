"""Étape 5 — Mesurer la qualité de la recherche sans appeler le modèle de génération."""
from __future__ import annotations

import json
from pathlib import Path

QUESTIONS = Path(__file__).parent / "data/questions.jsonl"
Source = tuple[str, int]   # (fichier, page)


def rang_premiere_bonne_source(trouves: list[list[Source]], attendues: list[Source]) -> int | None:
    """Renvoie le rang (à partir de 1) du premier passage qui contient une source attendue, ou None.

    trouves   : pour chaque passage renvoyé par la recherche, dans l'ordre, la liste de ses (fichier, page).
    attendues : les (fichier, page) qui contiennent la bonne réponse.
    """
    for rang, sources in enumerate(trouves, start=1):
        if any(source in attendues for source in sources):
            return rang
    return None


# La suite est fournie.

def charger_questions(chemin: Path = QUESTIONS) -> list[dict]:
    with open(chemin, encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f if ligne.strip()]


def hit_at_k(rangs: list[int | None], k: int) -> float:
    """Hit@k : part des questions dont la première bonne source est dans les k premiers résultats."""
    return sum(r is not None and r <= k for r in rangs) / len(rangs) if rangs else 0.0


def mrr(rangs: list[int | None]) -> float:
    """MRR : moyenne des 1 / rang (0 quand aucune bonne source n'est trouvée)."""
    return sum(1 / r if r else 0.0 for r in rangs) / len(rangs) if rangs else 0.0


def evaluer_recherche(questions: list[dict], connexion, methodes: list[str], k: int = 5) -> dict:
    from retrieval import rechercher

    resultats = {}
    for methode in methodes:
        rangs, details = [], []
        for q in questions:
            attendues = [(s["fichier"], s["page"]) for s in q["sources"]]
            if not attendues:
                continue
            trouves = rechercher(q["question"], connexion, methode=methode, top_k=k)
            rang = rang_premiere_bonne_source([[(r.fichier, p) for p in r.pages] for r in trouves], attendues)
            rangs.append(rang)
            details.append((q["id"], rang))
        resultats[methode] = {"hit@1": hit_at_k(rangs, 1), f"hit@{k}": hit_at_k(rangs, k),
                              f"mrr@{k}": mrr(rangs), "details": details}
    return resultats



def main():
    from support.outils import connexion

    questions = charger_questions()
    with connexion() as db:
        if not db.execute("SELECT count(*) FROM chunks").fetchone()[0]:
            print("L'index est vide. Faites l'étape 2, lancez docker compose restart api, "
                  "puis attendez « Index prêt » dans docker compose logs api.")
            return
        resultats = evaluer_recherche(questions, db, ["dense", "plein_texte", "hybride"])
    print(f"Évaluation sur {len(resultats['dense']['details'])} questions")
    print("Méthode          Hit@1     Hit@5   MRR@5")
    for methode, r in resultats.items():
        print(f"{methode:12} {r['hit@1']:9.2f} {r['hit@5']:9.2f} {r['mrr@5']:7.2f}")


if __name__ == "__main__":
    main()
