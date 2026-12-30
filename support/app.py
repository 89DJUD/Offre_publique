"""Interface de l'assistant : l'ingénieur avant-vente pose une question sur le dossier.

Démarrer les services avec docker compose up --build --wait
"""

import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
AUTEUR = "Rabab BELYA"

QUESTIONS = {
    "Q01 · Date d'ouverture": "Quelle est la date d'ouverture des plis ?",
    "Q03 · Caution": "Quel est le montant de la caution provisoire ?",
    "Q07 · Certifications": "Quelles certifications sont exigées pour le centre de données ?",
    "Q12 · Validité des offres": "Pendant combien de jours les offres restent-elles valables ?",
    "Q15 · Disponibilité": "Quel niveau de disponibilité (SLA) est exigé pour l'hébergement ?",
    "Autre question": "",
}
DOCUMENTS = {
    "avis.pdf": "Avis d'appel d'offres",
    "reglement_consultation.pdf": "Règlement de consultation",
    "eclaircissement_1.pdf": "Éclaircissement n° 1",
    "eclaircissement_2.pdf": "Éclaircissement n° 2",
}
STATUTS = {
    "repondu": ("Réponse trouvée", "green", ":material/check_circle:"),
    "information_absente": ("Information absente", "orange", ":material/search_off:"),
    "contradiction": ("Contradiction", "red", ":material/warning:"),
    "ambiguite": ("Ambiguïté", "violet", ":material/help:"),
}
CONFIANCES = {"haute": "green", "moyenne": "orange", "basse": "red"}

STYLE = """
<style>
.block-container {max-width: 1000px; padding-top: 4.5rem;}
.banniere {background: linear-gradient(120deg, #14304f 0%, #1c5a7a 60%, #1f7a68 100%);
           border-radius: 18px; padding: 2rem 2.2rem; margin-bottom: 1.2rem; color: #fff;}
.banniere .sur-titre {font-size: .85rem; color: #cfe8e2; margin-bottom: .4rem;}
.banniere .titre {font-size: 2rem; font-weight: 700; line-height: 1.2;}
.banniere .texte {color: #e4eef5; margin-top: .5rem;}
.banniere .auteur {display: inline-block; margin-top: 1.1rem; padding: .4rem 1rem; border-radius: 999px;
                   background: rgba(255,255,255,.16); font-weight: 600;}
.profil {text-align: center; padding: .4rem 0 .8rem;}
.profil .initiales {width: 68px; height: 68px; line-height: 68px; margin: 0 auto .7rem; border-radius: 50%;
                    background: #1f7a68; color: #fff; font-size: 1.5rem; font-weight: 700;}
.profil .nom {font-size: 1.2rem; font-weight: 700; color: #14304f;}
.profil .ecole {font-size: .88rem; color: #4d6174;}
.pied {text-align: center; color: #4d6174; font-size: .85rem; margin-top: 2.5rem;}
</style>
"""


def interroger(question: str) -> dict | None:
    """Envoie la question à l'API. Affiche l'erreur et renvoie None en cas d'échec."""
    try:
        r = httpx.post(f"{API_URL}/ask", json={"question": question}, timeout=640)
    except httpx.HTTPError as e:
        st.error(f"L'API ne répond pas : {e}")
        return None
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:                      # réponse qui n'est pas du JSON (erreur 500 brute)
            detail = r.text or "erreur inconnue, voir : docker compose logs api"
        st.error(f"Erreur {r.status_code} : {detail}")
        return None
    return r.json()


def afficher(question: str, data: dict) -> None:
    """Affiche la réponse, son statut et ses sources."""
    libelle, couleur, icone = STATUTS.get(data.get("statut", "repondu"), STATUTS["repondu"])
    confiance = data.get("confiance", "?")
    with st.container(border=True):
        with st.container(horizontal=True):
            st.badge(libelle, icon=icone, color=couleur)
            st.badge(f"Confiance {confiance}", color=CONFIANCES.get(confiance, "gray"))
        st.caption(question)
        st.markdown(f"#### {data['reponse']}")

        if data.get("sources"):
            st.markdown("**Sources citées**")
            for s in data["sources"]:
                pages = ", ".join(map(str, s["pages"]))
                nom = DOCUMENTS.get(s["fichier"], s["fichier"])
                st.markdown(f":material/description: **{nom}**, page(s) {pages} · `{s['fichier']}`")
        st.caption(f"Modèle : {data.get('modele', '?')} · {data.get('latence_s') or 0:.1f} s · "
                   f"{data.get('tokens_entree') or 0} tokens en entrée")


st.set_page_config(page_title=f"Assistant appels d'offres – {AUTEUR}", page_icon="📑", layout="wide")
st.html(STYLE)

with st.sidebar:
    initiales = "".join(mot[0] for mot in AUTEUR.split())
    st.html(f'<div class="profil"><div class="initiales">{initiales}</div><div class="nom">{AUTEUR}</div>'
            '<div class="ecole">Élève ingénieure<br>EMI, Rabat · Département MIS<br>2026-2027</div></div>')
    st.divider()
    st.markdown("**TP 3 – Assistant RAG**")
    st.caption("Encadrement : Prof. LAMRANI ALAOUI")
    st.markdown("**Dossier 02/F/2023**")
    for nom in DOCUMENTS.values():
        st.markdown(f":material/description: {nom}")

st.html(f"""<div class="banniere">
<div class="sur-titre">Appel d'offres 02/F/2023 · Hébergement et infogérance</div>
<div class="titre">Assistant d'analyse des appels d'offres</div>
<div class="texte">Posez une question sur le dossier : l'assistant répond en citant ses sources.</div>
<div class="auteur">Réalisé par {AUTEUR}</div></div>""")

choix = st.pills("Choisissez une question", list(QUESTIONS), default=next(iter(QUESTIONS)), required=True)
with st.form("demande", border=False):
    question = st.text_input("Votre question", value=QUESTIONS[choix], key=choix,
                             placeholder="Exemple : combien d'adresses IP publiques faut-il fournir ?")
    envoyer = st.form_submit_button("Demander", type="primary", icon=":material/send:")

if envoyer and len(question.strip()) < 3:
    st.warning("Écrivez une question d'au moins trois caractères.")
elif envoyer:
    st.session_state.pop("resultat", None)
    with st.spinner("Recherche dans le dossier… La réponse peut prendre une à deux minutes."):
        donnees = interroger(question.strip())
    if donnees:
        st.session_state["resultat"] = (question.strip(), donnees)

if "resultat" in st.session_state:
    afficher(*st.session_state["resultat"])

st.html(f'<div class="pied">{AUTEUR} · TP 3 RAG · EMI 2026-2027</div>')
