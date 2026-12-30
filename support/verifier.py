"""Tests courts des quatre fonctions du TP, sans appel au modèle de génération.

Utilisation : docker compose exec api python support/verifier.py encodage
              (ou recherche, prompt, evaluation)
"""
import sys


def verifier_encodage():
    import numpy as np
    from indexing import encodeur, encoder_documents
    textes = ["Ouverture des plis le 15 février.", "Caution provisoire de 19 584 dirhams.", "Monnaie : dirham."]
    m = encoder_documents(textes)
    assert isinstance(m, np.ndarray), "Renvoyez une matrice NumPy."
    assert m.shape == (3, 384), f"Pour 3 passages, la matrice doit faire 3 x 384, pas {m.shape}."
    assert np.allclose(np.linalg.norm(m, axis=1), 1, atol=1e-3), "Utilisez l'encodeur fourni (vecteurs normalisés)."
    attendu = encodeur().encoder(textes, "passage: ")
    assert np.allclose(m, attendu, atol=1e-4), \
        "Vérifiez le préfixe « passage: » (espace finale comprise) et l'ordre des passages."


def verifier_recherche():
    import retrieval
    from retrieval import Resultat

    def passage(i, score):
        return Resultat(f"P{i}", f"texte {i}", "avis.pdf", [1], 1, "", "avis", "02/F/2023", score)

    vecteur_question = object()
    appels = {}

    def faux_encoder_question(question):
        appels["question"] = question
        return vecteur_question

    def faux_lire_scores(connexion, vecteur, ao_reference=None):
        assert vecteur is vecteur_question, "Passez à lire_scores le vecteur de la question."
        appels["ao"] = ao_reference
        return [passage(1, 0.2), passage(2, 0.9), passage(3, 0.5), passage(4, 0.7)]

    retrieval.encoder_question, retrieval.lire_scores = faux_encoder_question, faux_lire_scores
    resultat = retrieval.rechercher_dense("Date d'ouverture ?", None, 3, "02/F/2023")
    assert appels.get("question") == "Date d'ouverture ?", "Encodez la question avec encoder_question."
    assert appels.get("ao") == "02/F/2023", "Transmettez ao_reference à lire_scores."
    assert len(resultat) == 3, "Renvoyez exactement n résultats."
    assert [r.chunk_id for r in resultat] == ["P2", "P4", "P3"], "Classez par score décroissant."


def verifier_prompt():
    from generation import SYSTEME, construire_prompt, formater_extraits
    from retrieval import Resultat
    extraits = [Resultat("A", "Ouverture le 15/02/2024.", "avis.pdf", [1], 1, "", "avis", "02/F/2023", 0.9),
                Resultat("B", "Report au 28/02/2024.", "eclaircissement_1.pdf", [1], 2, "", "eclaircissement",
                         "02/F/2023", 0.8)]
    question = "Quelle est la date d'ouverture des plis ?"
    messages = construire_prompt(question, extraits)
    assert isinstance(messages, list) and len(messages) == 2, "Renvoyez une liste de deux messages."
    assert all(isinstance(m, dict) and set(m) == {"role", "content"} for m in messages), \
        "Chaque message est un dictionnaire avec les clés role et content."
    assert [m["role"] for m in messages] == ["system", "user"], "Le premier message est system, le second user."
    assert messages[0]["content"] == SYSTEME, "Le message system contient la constante SYSTEME."
    user = messages[1]["content"]
    assert formater_extraits(extraits) in user, "Le message user contient formater_extraits(extraits)."
    assert question in user, "Le message user contient la question."
    assert user.index(formater_extraits(extraits)) < user.index(question), "Placez les extraits avant la question."


def verifier_evaluation():
    from evaluation import rang_premiere_bonne_source as rang
    passages = [[("a.pdf", 1)], [("b.pdf", 2), ("b.pdf", 3)], [("b.pdf", 3)]]
    assert rang(passages, [("a.pdf", 1)]) == 1, "Le premier rang vaut 1."
    assert rang(passages, [("a.pdf", 8), ("b.pdf", 3)]) == 2, "Vérifiez toutes les pages de chaque passage."
    assert rang(passages, [("a.pdf", 2)]) is None, "Le fichier et la page doivent correspondre."
    assert rang([], [("a.pdf", 1)]) is None, "Sans bonne source, renvoyez None."


ETAPES = {"encodage": verifier_encodage, "recherche": verifier_recherche,
          "prompt": verifier_prompt, "evaluation": verifier_evaluation}

if __name__ == "__main__":
    etape = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    if etape not in ETAPES:
        sys.exit(f"Indiquez une étape : {', '.join(ETAPES)}")
    try:
        ETAPES[etape]()
    except (AssertionError, NotImplementedError) as exc:
        sys.exit(f"À corriger — {exc}")
    print(f"Étape « {etape} » validée.")
    if etape == "evaluation":
        from evaluation import main
        main()
