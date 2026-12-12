"""Extraction, indexation et recherche des documents du corpus (RAG)."""

import hashlib
import os
from pathlib import Path

import chromadb
import requests
from chromadb.errors import NotFoundError
from pypdf import PdfReader

RACINE = Path(__file__).resolve().parent.parent
TAILLE, RECOUVREMENT = 800, 150
DOSSIER_INDEX = RACINE / "chroma_db"
NOM_COLLECTION = "documents"
TAILLE_LOT = 32


def extraire_textes(dossier: Path) -> list[dict]:
    """Extrait les pages PDF et les fichiers texte en conservant leurs sources."""
    dossier = Path(dossier)
    if not dossier.is_absolute():
        dossier = RACINE / dossier
    if not dossier.is_dir():
        raise FileNotFoundError(f"Dossier du corpus introuvable : {dossier}")

    documents = []
    fichiers = sorted(
        fichier for fichier in dossier.rglob("*")
        if fichier.is_file() and fichier.suffix.lower() in {".pdf", ".txt"}
    )
    for fichier in fichiers:
        source = str(fichier.relative_to(dossier))
        if fichier.suffix.lower() == ".pdf":
            lecteur = PdfReader(str(fichier))
            for numero_page, page in enumerate(lecteur.pages, start=1):
                texte = (page.extract_text() or "").strip()
                if texte:
                    documents.append({"texte": texte, "source": source, "page": numero_page})
        else:
            texte = fichier.read_text(encoding="utf-8").strip()
            if texte:
                documents.append({"texte": texte, "source": source, "page": None})

    return documents


def decouper(texte: str, taille: int = TAILLE, recouvrement: int = RECOUVREMENT) -> list[str]:
    """Découpe un texte en morceaux d'environ `taille` caractères avec recouvrement."""
    if taille <= 0:
        raise ValueError("taille doit être supérieure à zéro.")
    if recouvrement < 0 or recouvrement >= taille:
        raise ValueError("recouvrement doit être positif et inférieur à taille.")

    texte = " ".join(texte.split())
    morceaux = []
    debut = 0
    while debut < len(texte):
        fin = min(debut + taille, len(texte))
        if fin < len(texte):
            # Évite autant que possible de couper un mot à la limite du morceau.
            limite_mot = texte.rfind(" ", debut, fin)
            if limite_mot > debut + max(recouvrement, taille // 2):
                fin = limite_mot

        morceau = texte[debut:fin].strip()
        if morceau:
            morceaux.append(morceau)
        if fin >= len(texte):
            break
        debut = fin - recouvrement

    return morceaux


def _creer_embeddings(textes: list[str]) -> list[list[float]]:
    """Demande à Ollama les embeddings des textes, par lots limités."""
    base_url = os.getenv("EMBEDDING_BASE_URL", "http://localhost:11434").rstrip("/")
    modele = os.getenv("EMBEDDING_MODEL", "qwen3-embedding:0.6b")
    embeddings = []

    for debut in range(0, len(textes), TAILLE_LOT):
        lot = textes[debut:debut + TAILLE_LOT]
        try:
            reponse = requests.post(
                f"{base_url}/api/embed",
                json={"model": modele, "input": lot},
                timeout=120,
            )
            reponse.raise_for_status()
        except requests.RequestException as erreur:
            raise RuntimeError(
                f"Impossible de créer les embeddings avec Ollama ({modele}). "
                "Vérifiez qu'Ollama est lancé et que le modèle est installé."
            ) from erreur

        donnees = reponse.json()
        vecteurs = donnees.get("embeddings")
        if not isinstance(vecteurs, list) or len(vecteurs) != len(lot):
            raise RuntimeError("Ollama a renvoyé un nombre d'embeddings inattendu.")
        embeddings.extend(vecteurs)

    return embeddings


def indexer(dossier: Path | None = None) -> int:
    """Extrait, découpe et indexe le corpus dans ChromaDB ; renvoie le nombre de morceaux."""
    if dossier is None:
        dossier = Path(os.getenv("CORPUS_DIR", "data/corpus"))

    pages = extraire_textes(dossier)
    morceaux = []
    for page in pages:
        for numero_morceau, texte in enumerate(decouper(page["texte"]), start=1):
            morceaux.append({
                "texte": texte,
                "source": page["source"],
                "page": page["page"],
                "numero_morceau": numero_morceau,
            })
    if not morceaux:
        raise ValueError(f"Aucun texte PDF ou TXT exploitable trouvé dans {dossier}.")

    vecteurs = _creer_embeddings([morceau["texte"] for morceau in morceaux])
    client = chromadb.PersistentClient(path=str(DOSSIER_INDEX))
    collection = client.get_or_create_collection(
        name=NOM_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    # Remplace l'index précédent pour éviter de conserver des morceaux supprimés ou obsolètes.
    anciens_ids = collection.get()["ids"]
    if anciens_ids:
        collection.delete(ids=anciens_ids)

    for debut in range(0, len(morceaux), TAILLE_LOT):
        lot = morceaux[debut:debut + TAILLE_LOT]
        ids = [
            hashlib.sha256(
                f"{morceau['source']}|{morceau['page']}|{morceau['numero_morceau']}".encode("utf-8")
            ).hexdigest()
            for morceau in lot
        ]
        metadonnees = [
            {
                "source": morceau["source"],
                # ChromaDB n'accepte pas None comme métadonnée : -1 signifie « fichier TXT, sans page ».
                "page": morceau["page"] if morceau["page"] is not None else -1,
            }
            for morceau in lot
        ]
        collection.add(
            ids=ids,
            documents=[morceau["texte"] for morceau in lot],
            metadatas=metadonnees,
            embeddings=vecteurs[debut:debut + TAILLE_LOT],
        )

    return len(morceaux)


def chercher(requete: str, k: int = 4) -> list[dict]:
    """Renvoie les passages les plus proches avec source, page et score de similarité."""
    if not isinstance(requete, str) or not requete.strip():
        raise ValueError("La requête de recherche ne peut pas être vide.")
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 10:
        raise ValueError("k doit être un entier compris entre 1 et 10.")

    client = chromadb.PersistentClient(path=str(DOSSIER_INDEX))
    try:
        collection = client.get_collection(name=NOM_COLLECTION)
    except NotFoundError as erreur:
        raise RuntimeError("Index documentaire absent : lancez `python src/rag.py` d'abord.") from erreur
    if collection.count() == 0:
        raise RuntimeError("L'index documentaire est vide : lancez `python src/rag.py` d'abord.")

    vecteur_requete = _creer_embeddings([requete])[0]
    resultats = collection.query(
        query_embeddings=[vecteur_requete],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    passages = []
    for texte, metadonnees, distance in zip(
        resultats["documents"][0],
        resultats["metadatas"][0],
        resultats["distances"][0],
    ):
        page = metadonnees["page"]
        passages.append({
            "texte": texte,
            "source": metadonnees["source"],
            "page": page if page >= 1 else None,
            "score": round(1 - distance, 4),
        })
    return passages


if __name__ == "__main__":
    print(indexer(), "morceaux indexés")
