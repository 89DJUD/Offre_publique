"""Étape 1 — Ingestion : PDF -> texte -> chunks avec métadonnées.

Le parcours d'un document :
1. Lire le texte de chaque page avec pypdf.
2. Si une page n'a pas de texte (scan) ou un texte de mauvaise qualité (OCR
   médiocre intégré au PDF), la convertir en image et appliquer l'OCR
   Tesseract en français.
3. Découper le texte selon la structure du document :
   - règlement de consultation : un chunk par article (le sommaire est ignoré) ;
   - éclaircissement : un chunk par question-réponse ;
   - avis et autres : des paragraphes regroupés jusqu'à la taille maximale.
   Un article trop long est redécoupé par paragraphes, et chaque morceau garde
   le titre de son article (« contexte ») pour rester compréhensible seul.
4. Attacher à chaque chunk ses métadonnées (appel d'offres, fichier, type,
   version, pages) pour citer la source et gérer les modifications.

Lancement automatique avec docker compose up --build --wait.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml
from pypdf import PdfReader
from support.outils import charger_config

# --------------------------------------------------------------------------
# Structures de données
# --------------------------------------------------------------------------


@dataclass
class Page:
    """Le texte d'une page, et la façon dont il a été obtenu."""

    fichier: str
    numero: int          # numérotation à partir de 1, comme dans le PDF
    texte: str
    ocr: bool            # True si le texte vient de notre OCR


@dataclass
class Chunk:
    """Un morceau de document prêt à être indexé."""

    id: str              # identifiant stable, par exemple "02F2023-reglement_consultation-007"
    texte: str
    ao_reference: str    # "02/F/2023"
    fichier: str         # "reglement_consultation.pdf"
    type_document: str   # "avis", "reglement_consultation" ou "eclaircissement"
    version: int         # ordre de publication : le plus grand est le plus récent
    pages: list[int] = field(default_factory=list)
    section: str = ""    # "ARTICLE 9 : OFFRE TECHNIQUE", "Question 3"...
    contexte: str = ""   # en-tête ajouté devant le texte pour l'embedding

    def texte_a_indexer(self) -> str:
        """Texte réellement encodé : le contexte aide le modèle à situer le passage."""
        return f"{self.contexte}\n{self.texte}" if self.contexte else self.texte


# --------------------------------------------------------------------------
# 1. Extraction du texte, avec OCR si nécessaire
# --------------------------------------------------------------------------

# Lettres latines accentuées ou lettres arabes (les dossiers marocains sont souvent bilingues).
_MOT_PLAUSIBLE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ\u0600-\u06FF'’\-]{2,}$|^\d+([.,/:h]\d+)*$")


def qualite_texte(texte: str) -> float:
    """Part des « mots » qui ressemblent à de vrais mots ou nombres (entre 0 et 1).

    Un bon texte français dépasse 0,85. Un OCR raté contient beaucoup de
    fragments comme « VtvIWJ\\RF » ou « 2':; » et descend nettement plus bas.
    """
    jetons = [j.strip(".,;:!?()«»\"[]*°") for j in texte.split()]
    jetons = [j for j in jetons if j]
    if not jetons:
        return 0.0
    return sum(bool(_MOT_PLAUSIBLE.match(j)) for j in jetons) / len(jetons)


def page_est_scannee(texte: str, seuil: int) -> bool:
    """Renvoie True si la page n'a presque pas de texte extractible (c'est une image)."""
    return len(texte.strip()) < seuil


def page_est_une_photo(page_pdf, pixels_min: int = 1_000_000) -> bool:
    """Renvoie True si la page contient une image pleine page (un scan).

    Un scan peut contenir un texte caché produit par un OCR de qualité inconnue :
    c'est le cas des éclaircissements (« VtvIWJ\\RF 6,7 » au lieu de « VMWARE 6.7 »).
    Dans ce cas, on préfère refaire l'OCR avec nos propres réglages.
    Un logo dans un document Word ne compte pas : il est bien plus petit.
    """
    try:
        return any(im.image.width * im.image.height >= pixels_min for im in page_pdf.images)
    except (ValueError, OSError, KeyError, NotImplementedError):  # format d'image illisible
        return False


def _ocr_page(chemin_pdf: Path, numero: int, langue: str, dpi: int) -> str:
    """Convertit une page en image, puis applique Tesseract."""
    # Imports ici : ces bibliothèques ne servent qu'à l'OCR.
    import pytesseract
    from pdf2image import convert_from_path

    image = convert_from_path(str(chemin_pdf), dpi=dpi, first_page=numero, last_page=numero)[0]
    return pytesseract.image_to_string(image, lang=langue)


def extraire_pages(chemin_pdf: Path, cfg: dict | None = None) -> list[Page]:
    """Extrait le texte de chaque page, avec l'OCR pour les pages scannées ou de mauvaise qualité."""
    cfg = cfg or charger_config()["ocr"]
    pages = []
    for numero, page_pdf in enumerate(PdfReader(chemin_pdf).pages, start=1):
        texte = page_pdf.extract_text() or ""
        besoin_ocr = (
            page_est_scannee(texte, cfg["seuil_caracteres_par_page"])   # pas de texte du tout
            or page_est_une_photo(page_pdf)                              # scan avec texte caché douteux
            or qualite_texte(texte) < cfg["seuil_qualite"]               # texte présent mais illisible
        )
        if besoin_ocr:
            texte = _ocr_page(chemin_pdf, numero, cfg["langue"], cfg["dpi"])
        pages.append(Page(chemin_pdf.name, numero, nettoyer(texte), besoin_ocr))
    return pages


def nettoyer(texte: str) -> str:
    """Supprime les lignes parasites (traits, pointillés du sommaire) et les espaces en trop."""
    texte = re.sub("[\u200e\u200f\u202a-\u202e]", "", texte)    # marques de sens d'écriture (arabe)
    lignes = []
    for ligne in texte.splitlines():
        ligne = re.sub(r"\.{4,}.*$", "", ligne)          # pointillés de sommaire
        ligne = re.sub(r"[ \t]+", " ", ligne).strip()
        utiles = sum(c.isalnum() for c in ligne)
        if ligne and utiles < len(ligne) * 0.5:            # « ———— », « = », « | »...
            continue
        lignes.append(ligne)
    texte = "\n".join(lignes)
    return re.sub(r"\n{3,}", "\n\n", texte).strip()


# --------------------------------------------------------------------------
# 2. Découpage selon la structure du document
# --------------------------------------------------------------------------

# Un titre d'article : « ARTICLE 9 : OFFRE TECHNIQUE ». L'OCR lit parfois « T3 » pour « 13 ».
_TITRE_ARTICLE = re.compile(r"(?im)^[ \t]*ARTICLE\s+[0-9IlT]{1,3}\b.*$")
# Une question d'éclaircissement : « 1- question : », « 2-Question : », « I/- question : »...
_TITRE_QUESTION = re.compile(r"(?im)^.{0,8}?question\s*:")
_TITRE_ANNEXES = re.compile(r"(?m)^\s*ANNEXES\s*$")


def _assembler(pages: list[Page]) -> tuple[str, list[tuple[int, int]]]:
    """Colle les pages et note où chacune commence, pour retrouver la page d'un passage."""
    morceaux, debuts, position = [], [], 0
    for p in pages:
        debuts.append((position, p.numero))
        morceaux.append(p.texte)
        position += len(p.texte) + 2
    return "\n\n".join(morceaux), debuts


def _pages_entre(debut: int, fin: int, debuts: list[tuple[int, int]]) -> list[int]:
    """Numéros des pages couvertes par le passage [debut, fin[."""
    return [num for i, (pos, num) in enumerate(debuts)
            if pos < fin and (i + 1 == len(debuts) or debuts[i + 1][0] > debut)]


def _sections(texte: str, debuts: list[tuple[int, int]], titre: re.Pattern,
              ignorer: set[int]) -> list[tuple[str, int, int]]:
    """Coupe le texte à chaque titre. Renvoie (titre, début, fin) pour chaque section."""
    positions = [m for m in titre.finditer(texte)
                 if not set(_pages_entre(m.start(), m.end(), debuts)) & ignorer]
    sections = []
    if not positions or positions[0].start() > 0:
        fin = positions[0].start() if positions else len(texte)
        sections.append(("En-tête", 0, fin))
    for i, m in enumerate(positions):
        fin = positions[i + 1].start() if i + 1 < len(positions) else len(texte)
        sections.append((m.group(0).strip(), m.start(), fin))
    return sections


def _subdiviser(texte: str, taille_max: int) -> list[str]:
    """Regroupe les paragraphes en morceaux de taille_max caractères au plus."""
    morceaux, courant = [], ""
    for paragraphe in re.split(r"\n\s*\n", texte):
        paragraphe = paragraphe.strip()
        if not paragraphe:
            continue
        if courant and len(courant) + len(paragraphe) + 2 > taille_max:
            morceaux.append(courant)
            courant = ""
        while len(paragraphe) > taille_max:                 # paragraphe géant : coupe dure
            coupe = paragraphe.rfind(" ", 0, taille_max)
            coupe = coupe if coupe > 0 else taille_max
            morceaux.append(paragraphe[:coupe])
            paragraphe = paragraphe[coupe:].strip()
        courant = f"{courant}\n\n{paragraphe}" if courant else paragraphe
    if courant:
        # Un petit reste isolé (une ligne de fin d'article) n'a pas de sens seul :
        # on le rattache au morceau précédent, quitte à dépasser un peu la taille maximale.
        if morceaux and len(courant) < 300 and len(morceaux[-1]) + len(courant) <= taille_max * 1.3:
            morceaux[-1] = f"{morceaux[-1]}\n\n{courant}"
        else:
            morceaux.append(courant)
    return morceaux


def _pages_sommaire(pages: list[Page]) -> set[int]:
    """Repère les pages de sommaire, à ignorer : elles répètent les titres sans le contenu.

    Une page est un sommaire si elle contient le mot « SOMMAIRE », ou beaucoup de
    titres d'articles très rapprochés (moins de 120 caractères entre deux titres).
    """
    sommaire = set()
    for p in pages:
        titres = list(_TITRE_ARTICLE.finditer(p.texte))
        ecart_moyen = (titres[-1].start() - titres[0].start()) / (len(titres) - 1) if len(titres) > 1 else 0
        if re.search(r"(?i)\bsommaire\b", p.texte) or (len(titres) >= 5 and ecart_moyen < 120):
            sommaire.add(p.numero)
    return sommaire


def decouper(pages: list[Page], metadonnees: dict, cfg: dict | None = None) -> list[Chunk]:
    """Découpe un document en chunks selon sa structure (articles, questions, paragraphes).

    metadonnees : l'entrée du document dans metadata.yaml, complétée par
    « ao_reference » et « ao_slug ».
    """
    cfg = cfg or charger_config()["decoupage"]
    taille_max = cfg["taille_max_caracteres"]
    type_doc = metadonnees["type"]
    if type_doc == "reglement_consultation" and cfg["strategie"] != "fixe":
        # Le sommaire répète tous les titres sans le contenu : il attirerait les recherches
        # sans rien apporter. On vide ces pages avant le découpage.
        sommaire = _pages_sommaire(pages)
        pages = [Page(p.fichier, p.numero, "" if p.numero in sommaire else p.texte, p.ocr) for p in pages]
    texte, debuts = _assembler(pages)

    if cfg["strategie"] == "fixe":
        sections = [("", 0, len(texte))]
    elif type_doc == "reglement_consultation":
        # Un chunk par article ; les annexes (formulaires) sont découpées page par page.
        m = _TITRE_ANNEXES.search(texte)
        fin_articles = m.start() if m else len(texte)
        sections = _sections(texte[:fin_articles], debuts, _TITRE_ARTICLE, set())
        for pos, num in debuts:
            if pos >= fin_articles and pages[num - 1].texte.strip() not in ("", "ANNEXES"):
                sections.append((f"Annexes, page {num}", pos, pos + len(pages[num - 1].texte)))
    elif type_doc == "eclaircissement":
        # On garde la numérotation du document : « 3- question » devient « Question 3 ».
        # Une question sans numéro (« I/- question », souvent une demande de report) devient
        # « Demande préalable ».
        sections = []
        for t, d, f in _sections(texte, debuts, _TITRE_QUESTION, set()):
            if t != "En-tête":
                numero = re.match(r"\D*(\d+)", t.split("uestion")[0])
                t = f"Question {numero.group(1)}" if numero else "Demande préalable"
            sections.append((t, d, f))
    else:
        sections = [("", 0, len(texte))]

    chunks = []
    for titre, debut, fin in sections:
        contexte = f"[AO {metadonnees['ao_reference']} | {metadonnees['titre']}" + (f" | {titre}]" if titre else "]")
        if cfg["strategie"] == "fixe":
            morceaux = _fenetres(texte[debut:fin], taille_max, cfg["chevauchement_caracteres"])
        else:
            morceaux = _subdiviser(texte[debut:fin], taille_max)
        curseur = debut
        for morceau in morceaux:
            position = texte.find(morceau[:50], curseur)
            position = position if position >= 0 else curseur
            curseur = position + len(morceau)
            chunks.append(Chunk(
                id=f"{metadonnees['ao_slug']}-{Path(metadonnees['fichier']).stem}-{len(chunks) + 1:03d}",
                texte=morceau,
                ao_reference=metadonnees["ao_reference"],
                fichier=metadonnees["fichier"],
                type_document=type_doc,
                version=metadonnees["version"],
                pages=_pages_entre(position, curseur, debuts),
                section=titre,
                contexte=contexte,
            ))
    return chunks


def _fenetres(texte: str, taille: int, chevauchement: int) -> list[str]:
    """Découpage naïf en fenêtres de taille fixe, pour comparaison avec le découpage structurel."""
    pas = max(1, taille - chevauchement)
    return [texte[i:i + taille] for i in range(0, max(1, len(texte) - chevauchement), pas)]


# --------------------------------------------------------------------------
# 3. Traitement d'un dossier d'appel d'offres complet
# --------------------------------------------------------------------------


def ingerer_dossier(dossier_ao: Path, sortie: Path | None = None) -> list[Chunk]:
    """Traite tous les PDF d'un appel d'offres décrits dans son metadata.yaml.

    Le texte extrait est enregistré dans un dossier de sortie facultatif : on peut le
    relire pour vérifier l'OCR, et contrôler le découpage.
    """
    cfg = charger_config()
    meta = yaml.safe_load((dossier_ao / "metadata.yaml").read_text(encoding="utf-8"))
    ao_reference = meta["ao"]["reference"]
    ao_slug = re.sub(r"[^0-9A-Za-z]", "", ao_reference)

    tous = []
    for doc in meta["documents"]:
        print(f"Lecture de {doc['fichier']}…", flush=True)
        pages = extraire_pages(dossier_ao / doc["fichier"], cfg["ocr"])
        infos = {**doc, "ao_reference": ao_reference, "ao_slug": ao_slug}
        tous.extend(decouper(pages, infos, cfg["decoupage"]))

        if sortie:
            sortie.mkdir(parents=True, exist_ok=True)
            texte_pages = "\n\n".join(f"===== Page {p.numero} ({'OCR' if p.ocr else 'texte du PDF'}) =====\n{p.texte}"
                                      for p in pages)
            (sortie / f"{Path(doc['fichier']).stem}.txt").write_text(texte_pages, encoding="utf-8")

    if sortie:
        (sortie / "chunks.json").write_text(
            json.dumps([asdict(c) for c in tous], ensure_ascii=False, indent=2), encoding="utf-8")
    return tous
