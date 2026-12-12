# 06 — Guide technique

[← Retour au README](../README.md)

## Installation

Travaillez dans un **environnement dédié**, sinon l'installation peut modifier des bibliothèques partagées par vos autres projets.

```bash
conda create -n analyste python=3.11 -y
conda activate analyste
python -m pip install -r requirements.txt
cp .env.example .env
python src/check_setup.py
```

Dans Jupyter ou VS Code, choisissez le noyau **analyste**.

> Les messages `pip's dependency resolver ... incompatible` sont des **avertissements** : l'installation a réussi si la dernière ligne n'est pas `ERROR: Could not install`.

## Modèle

| Option | Configuration dans `.env` | Remarque |
| --- | --- | --- |
| Local (Ollama) | `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=qwen2.5:7b` | lancer `ollama serve` ; un modèle de 7 à 8 milliards de paramètres est nettement plus fiable qu'un modèle de 3 milliards pour les outils et les sorties structurées |
| API | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` du fournisseur | activer un plafond de dépense |

## Embeddings pour le RAG

Le projet utilise un modèle d'embeddings Ollama séparé du LLM. Dans `.env`, configurez :

```env
EMBEDDING_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=qwen3-embedding:0.6b
```

Téléchargez ce modèle une fois avec `ollama pull qwen3-embedding:0.6b`, puis indexez le corpus avec `python src/rag.py`. La base ChromaDB est écrite dans `chroma_db/`. Pour rechercher des passages, Ollama doit être lancé et répondre sur l'URL configurée.

## Versions MCP

`langchain-mcp-adapters` ne fonctionne pas encore avec `mcp` 2.x. Les versions testées ensemble sont fixées dans `requirements.txt` : `mcp==1.30.0` et `langchain-mcp-adapters==0.3.2`. Le serveur s'écrit avec la classe `FastMCP` du SDK officiel :

```python
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("analyste")

@mcp.tool()          # avec les parenthèses
def mon_outil(...): ...
```

## Erreurs fréquentes

| Erreur | Cause | Solution |
| --- | --- | --- |
| `McpError: Connection closed` | le serveur MCP plante au démarrage | le lancer à la main (`python src/mcp_server.py`) pour lire son erreur |
| `ImportError: cannot import name 'RequestContext'` | `mcp` en version 2.x | `pip install "mcp==1.30.0"`, puis redémarrer le noyau |
| Le serveur MCP ne trouve pas ses bibliothèques | il est lancé avec un autre Python | lancer le serveur avec `sys.executable` et un chemin absolu |
| `UnsupportedOperation: fileno` (Windows, dans Jupyter) | la sortie d'erreur du notebook n'est pas un vrai fichier, or le client MCP en a besoin pour lancer le serveur | avant de créer le client : `sys.stderr = open("mcp_stderr.log", "a", encoding="utf-8")` |
| `APIConnectionError: Connection error` | le LLM ne répond pas | lancer Ollama (`ollama serve`) ou vérifier `LLM_BASE_URL` |
| `LLM_MODEL est vide` | `.env` absent ou non relu | créer `.env` à la racine du projet, redémarrer le noyau |
| `ValidationError` sur une sortie structurée | le modèle répond dans un mauvais format | utiliser `src/sortie.py` (`structurer`), qui réessaie et valide |
| Cellule qui ne se termine pas | génération sans fin d'un petit modèle | `max_tokens` et `timeout` sont fixés dans `src/llm.py` ; interrompre et vérifier le modèle |
| `print` dans le serveur MCP casse le dialogue | stdout est le canal du protocole | ne jamais utiliser `print` dans le serveur ; écrire dans un fichier de log ou sur stderr |

## Exécution contrôlée du code généré

`src/viz_pipeline.py` n'accepte pas du Python arbitraire. Il analyse le code avec `ast` et autorise uniquement une affectation `figures = [...]` composée de 1 à 4 appels à des fonctions Plotly Express autorisées, avec `df` comme argument et des valeurs littérales pour les options. Les imports, les autres instructions et les accès à des attributs non autorisés sont refusés avant `exec`.

Cette liste d'autorisation et l'espace d'exécution sans builtins limitent fortement ce que le code généré peut faire. Cela reste une isolation pédagogique dans le processus courant, et non une frontière de sécurité contre un attaquant déterminé ; une application exposée à du code hostile devrait exécuter le traitement dans un sous-processus isolé avec limites système et délai maximal.

## Streamlit

```bash
streamlit run src/app.py
```

L'application met le graphe compilé en cache avec `st.cache_resource` et conserve un `thread_id` par session Streamlit. Le graphe est asynchrone si vous utilisez les outils MCP : l'application l'appelle avec `asyncio.run(graphe.ainvoke(...))`.

Lors d'une demande de visualisation, l'application affiche l'aperçu Plotly, le code et le journal avant de reprendre le graphe. La validation reprend le même `thread_id` avec `Command(resume={"action": "valider"})`. Une demande de correction utilise `Command(resume={"action": "modifier", "remarque": "..."})`. Le dashboard n'est exporté et proposé au téléchargement qu'après validation.
