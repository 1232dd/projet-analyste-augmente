# 03 — Architecture

[← Retour au README](../README.md)

## 1. Vue d'ensemble

![Schéma de l'architecture complète du projet](schema_architecture.svg)

[Ouvrir le schéma SVG dans un fichier séparé](schema_architecture.svg).

Le client MCP lance le serveur en `stdio`. Les outils MCP donnent accès au dataset et à la recherche documentaire ; la visualisation charge le même dataset via `dataset.py`. L'indexation des documents est effectuée avant les requêtes. Le LLM de conversation sert au routage, aux agents et à la recommandation de graphiques ; le modèle d'embeddings sert à l'index RAG.

Le `StateGraph` est compilé avec un checkpointer : la mémoire et la reprise après `interrupt` dépendent du même `thread_id`.

## 2. L'état du graphe

Proposition minimale, à adapter :

```python
class EtatAssistant(TypedDict):
    messages: Annotated[list, add_messages]   # historique de la conversation
    destination: str                          # décision du routeur
    figures: list                             # figures Plotly produites
    code: str                                 # dernier code généré
    journal: list[str]                        # essais de la boucle de réparation
    dashboard: str | None                     # chemin du fichier HTML exporté
```

Les figures Plotly sont stockées sous forme de chaînes JSON dans l'état, afin que le checkpointer puisse les sérialiser.

## 3. Le routeur

- Il classe la dernière demande en `documentation`, `analyse` ou `visualisation`.
- Sa sortie est un **modèle Pydantic** dont le **premier champ est un raisonnement** (chain-of-thought), puis la décision :

```python
class Route(BaseModel):
    raisonnement: str = Field(description="En 2 phrases : ce que demande l'utilisateur et quelle source y répond")
    destination: Literal["documentation", "analyse", "visualisation"]
```

- L'arête conditionnelle lit `etat["destination"]`.

## 4. Le serveur MCP

Un serveur unique (`src/mcp_server.py`), lancé en `stdio` par le client `MultiServerMCPClient`. Contrats minimaux :

| Outil | Entrée | Sortie | Rôle |
| --- | --- | --- | --- |
| `resumer_dataset` | `max_lignes: int` (borné) | texte : schéma, types, statistiques, échantillon | donner au LLM une vue du dataset qui tient dans le contexte |
| `statistiques` | colonne, regroupement facultatif, opération (liste fermée) | texte ou tableau court | répondre aux questions chiffrées |
| `chercher_documentation` | `requete: str`, `k: int` (borné) | liste de passages avec leur source (fichier, page) | RAG |

Pour chaque outil : **docstring précise** (c'est le prompt de l'outil), **arguments bornés**, **erreur renvoyée comme message lisible** au lieu d'une exception.

## 5. La branche documentation (RAG)

1. **Indexation** (une fois, `src/rag.py`) : extraction du texte, **découpage** (taille et recouvrement à justifier), embeddings, base vectorielle (ChromaDB). Chaque morceau garde ses métadonnées : fichier et page.
2. **Recherche** : l'outil MCP `chercher_documentation` renvoie les passages les plus proches.
3. **Réponse** : un agent (ou un nœud) qui appelle l'outil, puis répond **en citant ses sources** (fichier, page). S'il ne trouve rien, il le dit.

## 6. La branche analyse

- Un agent **ReAct** (`create_agent`) avec les outils MCP `resumer_dataset` et `statistiques`.
- Un **system prompt** qui fixe au moins : ne jamais donner un chiffre sans l'avoir calculé avec un outil ; dire quand une question dépasse les données.
- Une `recursion_limit`.

## 7. La branche visualisation (pipeline)

Le pipeline est un **workflow**, dans `src/viz_pipeline.py`, appelable **seul** :

```mermaid
flowchart LR
    A[résumé du dataset] --> B[recommandation JSON<br/>raisonnement + graphiques]
    B --> C[génération du code Plotly]
    C --> D[extraction du code]
    D --> E{exécution isolée}
    E -->|erreur, essai < 3| F[réparation :<br/>code + erreur renvoyés au LLM]
    F --> D
    E -->|succès| G[figures]
    G --> H[dashboard HTML multi-figures]
```

| Étape | Exigence |
| --- | --- |
| Recommandation | sortie JSON validée (Pydantic), avec un champ `raisonnement` puis la liste des graphiques (type, colonnes, options, titre, justification) ; une demande de pourcentage des effectifs active `histnorm="percent"` pour l'histogramme |
| Génération | le prompt contient le résumé du dataset et la recommandation, **pas les données brutes** |
| Exécution isolée | analyse AST stricte : une affectation `figures = [...]` contenant uniquement des appels Plotly Express autorisés sur `df`, avec des mots-clés et valeurs littérales limités ; aucun import, accès fichier ou réseau |
| Réparation | 3 essais au maximum ; chaque essai est consigné dans un journal |
| Mesures | le journal indique le temps du résumé, des recommandations, du code et de l'exécution ; l'interface affiche les temps du routage, des agents et de l'export |
| Taux par catégorie | une colonne binaire `0/1` est moyennée par catégorie puis convertie en pourcentage |
| Réponse après graphique | l'assistant commente les valeurs déjà présentes dans les figures, sans envoyer de lignes supplémentaires au LLM |
| Dashboard | plusieurs figures dans **un seul fichier HTML** |

Le nœud `visualisation` du graphe appelle ce pipeline et conserve les figures, le dernier code généré et le journal dans l'état. Un `interrupt` présente ces éléments pour validation. Le graphe accepte `Command(resume={"action": "valider"})` pour exporter le dashboard dans `outputs/`, ou `Command(resume={"action": "modifier", "remarque": "..."})` pour régénérer les graphiques et demander une nouvelle validation. Si une modification échoue, l'ancienne figure est conservée et le journal de l'échec est présenté. Les fichiers d'export ont un nom unique.

## 8. La mémoire

- **Court terme** : checkpointer + `thread_id` (une conversation par onglet Streamlit).
- **Contexte long** : quand l'historique dépasse N messages, un nœud résume les anciens messages et les remplace par ce résumé.

## 9. L'interface Streamlit

- Le graphe est construit une seule fois avec `st.cache_resource` ; l'historique et un `thread_id` par session sont conservés dans `st.session_state`.
- Le chat affiche l'historique des échanges et désactive la saisie pendant la validation d'un graphique.
- Quand le graphe s'arrête sur `interrupt`, l'interface affiche le code, le journal et l'aperçu Plotly. **Valider** reprend avec `Command(resume={"action": "valider"})` ; une remarque reprend avec `Command(resume={"action": "modifier", "remarque": "..."})`.
- Après approbation, l'application permet de télécharger le dashboard HTML.
