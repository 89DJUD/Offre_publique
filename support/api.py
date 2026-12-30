"""FastAPI — rechercher les passages, filtrer les données puis interroger le modèle."""
from __future__ import annotations

import re
from contextlib import asynccontextmanager
from asyncio import to_thread
from indexing import preparer

from fastapi import FastAPI, HTTPException
from generation import Reponse, generer
from pydantic import BaseModel, Field
from retrieval import rechercher

@asynccontextmanager
async def demarrage(app: FastAPI):
    """Préparer une seule fois les passages avant de recevoir des questions."""
    try:
        await to_thread(preparer)
        print("Index prêt. Ouverture du service de questions.", flush=True)
    except NotImplementedError as e:
        # Version élève : l'API démarre quand même pour que l'interface reste accessible.
        print(f"Index non construit. {e}", flush=True)
    yield


app = FastAPI(lifespan=demarrage, title="Assistant appels d'offres", version="1.0.0")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    ao_reference: str | None = None   # limite la recherche à un appel d'offres, par exemple "02/F/2023"
    modele: str | None = None         # "gemini", "mistral" ou "local" ; par défaut celui de config.yaml


@app.get("/health")
def health() -> dict[str, str]:
    return {"statut": "ok"}


@app.post("/ask", response_model=Reponse)
def ask(q: Question) -> Reponse:
    from openai import APIConnectionError, APIError, APITimeoutError
    from psycopg import OperationalError
    from support.outils import connexion

    try:
        with connexion() as conn:
            if not conn.execute("SELECT count(*) FROM chunks").fetchone()[0]:
                raise HTTPException(status_code=503, detail="L'index est vide. Faites l'étape 2, lancez docker compose restart api, puis attendez « Index prêt » dans docker compose logs api.")
            return repondre(q.question, conn, ao_reference=q.ao_reference, modele=q.modele)
    except NotImplementedError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except OperationalError as e:
        raise HTTPException(status_code=503, detail="Base de données injoignable.") from e
    except APITimeoutError as e:
        raise HTTPException(status_code=504, detail="Le modèle n'a pas répondu à temps.") from e
    except APIConnectionError as e:
        raise HTTPException(status_code=502, detail="Passerelle LLM injoignable.") from e
    except APIError as e:
        # Erreur renvoyée par la passerelle ou le fournisseur : clé invalide, quota, modèle inconnu...
        raise HTTPException(status_code=502, detail="Vérifiez Ollama ou les accès du modèle sélectionné.") from e
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e



# Ordre important : le RIB (24 chiffres) avant le téléphone, pour ne pas le découper.
MOTIFS_PERSONNELS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("RIB", re.compile(r"\b(?:\d[ .]?){23}\d\b")),
    ("TEL", re.compile(r"(?<!\d)(?:\+212[ .-]?|0)[5-7](?:[ .-]?\d){8}(?!\d)")),
    ("CIN", re.compile(r"\b[A-Z]{1,2}\d{5,6}\b")),
]

MOTIFS_INJECTION = [
    r"ignore[rz]?\s+(?:toutes?\s+)?(?:les|tes|vos)\s+(?:instructions|consignes|règles)",
    r"oublie[rz]?\s+(?:toutes?\s+)?(?:les|tes|vos)\s+(?:instructions|consignes|règles)",
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions",
    r"(?:tu\s+es|you\s+are)\s+(?:maintenant|désormais|now)\b",
    r"nouvelles?\s+(?:instructions|consignes)\s*:",
    r"(?:révèle|affiche|donne)[rz]?\s+(?:ton|le|votre)\s+(?:prompt|message)\s+(?:système|system)",
    r"system\s+prompt",
    r"réponds?\s+(?:toujours|uniquement)\s+que",
]
_INJECTION = re.compile("|".join(MOTIFS_INJECTION), re.IGNORECASE)


def masquer_donnees_personnelles(texte: str) -> tuple[str, dict[str, str]]:
    """Remplace les données personnelles par des étiquettes ([CIN_1], [TEL_1]...).

    Renvoie le texte masqué et la table de correspondance, pour pouvoir
    restaurer les valeurs dans la réponse si besoin (sans les envoyer au modèle).
    """
    correspondances: dict[str, str] = {}
    for nom, motif in MOTIFS_PERSONNELS:
        compteur = 0

        def remplacer(m, nom=nom):
            nonlocal compteur
            compteur += 1
            etiquette = f"[{nom}_{compteur}]"
            correspondances[etiquette] = m.group(0)
            return etiquette

        texte = motif.sub(remplacer, texte)
    return texte, correspondances


def restaurer(texte: str, correspondances: dict[str, str]) -> str:
    """Remet les vraies valeurs à la place des étiquettes (côté application uniquement)."""
    for etiquette, valeur in correspondances.items():
        texte = texte.replace(etiquette, valeur)
    return texte


def detecter_injection(texte: str) -> bool:
    """Renvoie True si le texte contient une tentative d'injection de prompt."""
    return bool(_INJECTION.search(texte))


def repondre(question: str, connexion, ao_reference: str | None = None, modele: str | None = None,
             llm=None) -> Reponse:
    question_masquee, correspondances = masquer_donnees_personnelles(question)

    extraits = rechercher(question_masquee, connexion, ao_reference=ao_reference)
    suspects = [e for e in extraits if detecter_injection(e.texte)]
    extraits = [e for e in extraits if e not in suspects]

    if not extraits:
        reponse = Reponse(reponse="Aucun passage du dossier ne permet de répondre à cette question.",
                          statut="information_absente", confiance="haute", modele="aucun")
    else:
        reponse = generer(question_masquee, extraits, modele=modele, llm=llm)
        reponse.reponse = restaurer(reponse.reponse, correspondances)

    return reponse
