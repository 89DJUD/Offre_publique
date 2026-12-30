"""Étape 2 — Encoder les passages en vecteurs et les enregistrer dans PostgreSQL."""
from __future__ import annotations

import json
from functools import lru_cache
from hashlib import sha256

import numpy as np
from support.ingestion import Chunk, ingerer_dossier
from support.outils import RACINE, charger_config, connexion


def encoder_documents(textes: list[str]) -> np.ndarray:
    """Encode une liste de passages et renvoie une matrice NumPy (nombre de passages x 384).

    La ligne i de la matrice est le vecteur du passage textes[i].
    Les modèles E5 attendent le préfixe « passage: » devant chaque document.
    """
    return encodeur().encoder(textes, "passage: ")


# La suite est fournie.

def encoder_question(question: str) -> np.ndarray:
    """Encode une question (préfixe « query: ») et renvoie un vecteur de 384 valeurs."""
    return encodeur().encoder([question], "query: ")[0]


class EncodeurE5:
    """Encodeur ONNX pour le modèle multilingual-e5-small.

    1. Tokenisation   : le texte devient une suite d'identifiants de tokens.
    2. Transformer    : le modèle produit un vecteur par token (lot x tokens x 384).
    3. Mean pooling   : moyenne des vecteurs des vrais tokens -> un vecteur par texte.
    4. Normalisation  : division par la norme L2. Le produit scalaire de deux
                        vecteurs est alors leur similarité cosinus.
    """

    def __init__(self, depot: str, fichier_onnx: str, fichier_tokenizer: str, longueur_max: int = 512):
        # Imports ici : le téléchargement n'a lieu qu'au premier usage.
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        chemin_modele = hf_hub_download(depot, fichier_onnx)          # mis en cache dans HF_HOME
        chemin_tokenizer = hf_hub_download(depot, fichier_tokenizer)

        self.tokenizer = Tokenizer.from_file(chemin_tokenizer)
        self.tokenizer.enable_truncation(max_length=longueur_max)
        self.tokenizer.enable_padding()
        self.session = ort.InferenceSession(chemin_modele, providers=["CPUExecutionProvider"])
        self.entrees = {e.name for e in self.session.get_inputs()}

    def encoder(self, textes: list[str], prefixe: str, taille_lot: int = 16) -> np.ndarray:
        """Renvoie une matrice (nombre de textes x 384) de vecteurs normalisés."""
        vecteurs = []
        for i in range(0, len(textes), taille_lot):
            lot = self.tokenizer.encode_batch([prefixe + t for t in textes[i:i + taille_lot]])
            ids = np.array([e.ids for e in lot], dtype=np.int64)
            masque = np.array([e.attention_mask for e in lot], dtype=np.int64)
            entrees = {"input_ids": ids, "attention_mask": masque}
            if "token_type_ids" in self.entrees:
                entrees["token_type_ids"] = np.zeros_like(ids)

            sorties_tokens = self.session.run(None, entrees)[0]           # (lot, tokens, 384)

            # Mean pooling : moyenne des vecteurs des vrais tokens uniquement.
            m = masque[:, :, None].astype(np.float32)
            moyennes = (sorties_tokens * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
            vecteurs.append(moyennes)

        return normaliser(np.vstack(vecteurs))


def normaliser(matrice: np.ndarray) -> np.ndarray:
    """Divise chaque ligne par sa norme L2 : après cela, cosinus = produit scalaire."""
    normes = np.linalg.norm(matrice, axis=1, keepdims=True)
    return matrice / np.clip(normes, 1e-12, None)


@lru_cache
def encodeur() -> EncodeurE5:
    """L'encodeur choisi dans config.yaml, chargé une seule fois."""
    cfg = charger_config()["embeddings"]
    return EncodeurE5(cfg["depot"], cfg["fichier_onnx"], cfg["fichier_tokenizer"], cfg["longueur_max"])


SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id            text PRIMARY KEY,
    ao_reference  text NOT NULL,
    fichier       text NOT NULL,
    type_document text NOT NULL,
    version       integer NOT NULL,
    pages         integer[] NOT NULL,
    section       text,
    contexte      text,
    texte         text NOT NULL,
    embedding     vector({dimension}) NOT NULL,
    tsv           tsvector GENERATED ALWAYS AS
                  (to_tsvector('french', coalesce(contexte, '') || ' ' || texte)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_ao ON chunks (ao_reference);
"""


def creer_table(connexion, dimension: int | None = None) -> None:
    """Crée la table chunks, l'index vectoriel (HNSW) et l'index plein texte (GIN)."""
    dimension = dimension or charger_config()["embeddings"]["dimension"]
    connexion.execute(SCHEMA.format(dimension=dimension))


def indexer(chunks: list[Chunk], connexion, vecteurs=None) -> int:
    """Enregistre les passages et leurs vecteurs. Renvoie le nombre de passages indexés."""
    if not chunks:
        return 0
    if vecteurs is None:
        vecteurs = encoder_documents([c.texte_a_indexer() for c in chunks])
    vecteurs = np.asarray(vecteurs)
    dimension = charger_config()["embeddings"]["dimension"]
    if vecteurs.shape != (len(chunks), dimension):
        raise ValueError(f"encoder_documents doit renvoyer une matrice {len(chunks)} x {dimension}, "
                         f"pas {vecteurs.shape}.")

    with connexion.transaction():
        for ao in {c.ao_reference for c in chunks}:
            connexion.execute("DELETE FROM chunks WHERE ao_reference = %s", (ao,))
        with connexion.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (id, ao_reference, fichier, type_document, version,
                                       pages, section, contexte, texte, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                [(c.id, c.ao_reference, c.fichier, c.type_document, c.version,
                  c.pages, c.section, c.contexte, c.texte, v) for c, v in zip(chunks, vecteurs, strict=True)],
            )
    return len(chunks)


def cle_index(dossier, config) -> str:
    """Empreinte des documents et du code de préparation : si elle change, on réindexe."""
    reglages = {nom: config[nom] for nom in ("ocr", "decoupage", "embeddings")}
    fichiers = [dossier / "metadata.yaml", *sorted(dossier.glob("*.pdf")),
                RACINE / "support/ingestion.py", RACINE / "indexing.py"]
    contenus = {f.relative_to(RACINE).as_posix(): sha256(f.read_bytes()).hexdigest() for f in fichiers}
    donnees = json.dumps({"reglages": reglages, "fichiers": contenus}, sort_keys=True, ensure_ascii=False)
    return "v3:" + sha256(donnees.encode("utf-8")).hexdigest()


def preparer() -> None:
    """Réutilise l'index quand les documents et leur traitement sont inchangés."""
    dossier = RACINE / "data"
    cle = cle_index(dossier, charger_config())
    with connexion() as db:
        creer_table(db)
        db.execute("CREATE TABLE IF NOT EXISTS preparation (cle text PRIMARY KEY, total int)")
        total = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        if total and db.execute("SELECT 1 FROM preparation WHERE cle=%s AND total=%s", (cle, total)).fetchone():
            print(f"Index déjà prêt. {total} passages disponibles.")
            return
        passages = ingerer_dossier(dossier)
        if not passages:
            raise RuntimeError("Aucun passage extrait. Vérifiez les PDF.")
        print(f"{len(passages)} passages extraits. Calcul des vecteurs E5…")
        with db.transaction():
            db.execute("DELETE FROM chunks")
            n = indexer(passages, db)
            db.execute("DELETE FROM preparation")
            db.execute("INSERT INTO preparation VALUES (%s, %s)", (cle, n))
        print(f"{n} passages indexés.")


if __name__ == "__main__":
    preparer()
