"""Serveur MCP du projet.

Il expose les outils utilisés par l'assistant. Le client le lance en stdio :
    python src/mcp_server.py
Ne jamais utiliser print() ici : stdout est le canal du protocole MCP.
"""

import pandas as pd
# FastMCP transforme les fonctions décorées avec @mcp.tool() en outils MCP.
from mcp.server.fastmcp import FastMCP
from dataset import charger_dataset

# Crée le serveur MCP nommé « analyste ».
mcp = FastMCP("analyste")


# Charge le dataset une seule fois à l'import du module ; les outils partagent ce DataFrame.
DATASET = charger_dataset()


# Enregistre la fonction suivante comme outil que le client MCP peut appeler.
@mcp.tool()
# max_lignes est le paramètre fourni par le client ; la fonction renvoie du texte.
def resumer_dataset(max_lignes: int = 10) -> str:
    """Résume le dataset chargé : dimensions, colonnes, types, valeurs manquantes,
    statistiques ou fréquences des colonnes et un petit échantillon. Utilisez cet
    outil avant de proposer une analyse ou des graphiques. max_lignes doit être entre 1 et 20.
    """
    # Vérifie que le paramètre est un entier valide (bool est exclu même si bool hérite de int).
    if not isinstance(max_lignes, int) or isinstance(max_lignes, bool) or not 1 <= max_lignes <= 20:
        # Retourne une erreur lisible au lieu de produire une sortie trop grande.
        return "Erreur : max_lignes doit être un entier compris entre 1 et 20."

    # Prépare les premières lignes de la réponse, qui indiquent les dimensions du CSV.
    lignes = [
        # len(DATASET) compte les lignes ; len(DATASET.columns) compte les colonnes.
        f"Dataset : {len(DATASET)} lignes, {len(DATASET.columns)} colonnes.",
        # Cette ligne sert de titre pour la liste qui suit.
        "Colonnes et aperçu :",
    ]
    # Parcourt une colonne à la fois pour produire un résumé lisible.
    for colonne in DATASET.columns:
        # serie contient toutes les valeurs d'une seule colonne.
        serie = DATASET[colonne]
        # Compte les valeurs différentes, sans compter les valeurs manquantes.
        uniques = serie.nunique(dropna=True)
        # Commence le résumé avec le nom, le type pandas et le nombre de valeurs absentes.
        details = f"- {colonne} ({serie.dtype}), {serie.isna().sum()} valeur(s) manquante(s)"
        # Heuristique : une colonne numérique avec beaucoup de valeurs distinctes est traitée comme une mesure.
        if pd.api.types.is_numeric_dtype(serie) and uniques > 20:
            # describe() calcule les principales statistiques descriptives de la colonne.
            stats = serie.describe()
            # Ajoute moyenne, médiane, minimum et maximum ; .3g limite l'affichage à trois chiffres significatifs.
            details += (
                f" ; moyenne={stats['mean']:.3g}, médiane={serie.median():.3g},"
                f" min={stats['min']:.3g}, max={stats['max']:.3g}"
            )
        # Les petites colonnes numériques (souvent des catégories codées) et les colonnes texte arrivent ici.
        else:
            # Compte les cinq valeurs les plus fréquentes ; dropna=False inclut aussi les valeurs manquantes.
            frequences = serie.value_counts(dropna=False).head(5).to_dict()
            # Ajoute ces fréquences au résumé.
            details += f" ; valeurs fréquentes={frequences}"
        # Ajoute le résumé de cette colonne à la réponse finale.
        lignes.append(details)

    # Ajoute un échantillon limité du tableau pour donner quelques exemples de lignes.
    lignes.extend([
        # Indique combien de lignes d'exemple seront affichées.
        f"Échantillon ({min(max_lignes, len(DATASET))} ligne(s)) :",
        # head() prend les premières lignes ; to_string() les convertit en texte sans index pandas.
        DATASET.head(max_lignes).to_string(index=False),
    ])
    # Assemble les différentes parties avec un saut de ligne entre chacune.
    return "\n".join(lignes)


# Enregistre aussi cette fonction comme outil MCP.
@mcp.tool()
# colonne est la mesure ; operation indique le calcul ; groupe_par est facultatif.
def statistiques(colonne: str, operation: str = "mean", groupe_par: str | None = None) -> str:
    """Calcule une statistique sur une colonne du dataset. Opérations autorisées :
    mean, median, sum, min, max, count et nunique. Le regroupement est facultatif ;
    les résultats groupés sont limités aux 50 premières catégories. Renvoie un message
    lisible si la colonne, l'opération ou les types ne conviennent pas.
    """
    # Liste fermée des opérations autorisées : le client ne peut pas demander n'importe quel calcul.
    operations = {"mean", "median", "sum", "min", "max", "count", "nunique"}
    # Vérifie que la colonne à calculer existe bien dans le CSV.
    if colonne not in DATASET.columns:
        # Inclut les colonnes disponibles pour aider à corriger la demande.
        return f"Erreur : colonne inconnue « {colonne} ». Colonnes disponibles : {', '.join(DATASET.columns)}."
    # Vérifie que le nom de l'opération appartient à la liste autorisée.
    if operation not in operations:
        # sorted() trie les choix pour présenter un message stable et lisible.
        return f"Erreur : opération inconnue « {operation} ». Opérations autorisées : {', '.join(sorted(operations))}."
    # Si un regroupement est demandé, vérifie que cette colonne existe elle aussi.
    if groupe_par is not None and groupe_par not in DATASET.columns:
        return f"Erreur : colonne de regroupement inconnue « {groupe_par}»."
    # Empêche de comparer une colonne à elle-même, ce qui ne donnerait pas un regroupement utile.
    if groupe_par == colonne:
        return "Erreur : la colonne à mesurer et la colonne de regroupement doivent être différentes."

    # Récupère la colonne demandée comme série pandas.
    serie = DATASET[colonne]
    # Ces opérations nécessitent des valeurs numériques.
    operations_numeriques = {"mean", "median", "sum", "min", "max"}
    # Refuse une moyenne ou une somme sur du texte, qui n'aurait pas de sens pour ce projet.
    if operation in operations_numeriques and not pd.api.types.is_numeric_dtype(serie):
        return f"Erreur : l’opération {operation} nécessite une colonne numérique."

    # Certaines opérations pandas peuvent échouer selon les types ou les données.
    try:
        # Sans groupe_par, calcule une seule valeur sur toute la colonne.
        if groupe_par is None:
            # nunique compte les valeurs distinctes ; les autres opérations sont appelées par leur nom.
            resultat = serie.nunique(dropna=True) if operation == "nunique" else getattr(serie, operation)()
            # Formate le résultat en texte que l'agent peut transmettre à l'utilisateur.
            return f"{operation}({colonne}) = {resultat}"

        # Avec groupe_par, découpe les lignes en groupes puis calcule l'opération dans chaque groupe.
        # Exemple : moyenne de Customer Value séparément pour chaque valeur de Churn.
        resultat = DATASET.groupby(groupe_par, dropna=False, sort=False)[colonne].agg(operation)
        # Mémorise le nombre de groupes avant de limiter le résultat affiché.
        total_groupes = len(resultat)
        # Garde au plus 50 groupes pour éviter une réponse MCP excessivement longue.
        resultat = resultat.head(50)
        # Convertit le tableau de résultats groupés en texte.
        texte = resultat.to_string()
        # Si des groupes ont été masqués, l'indique explicitement dans la réponse.
        if total_groupes > 50:
            texte += f"\nAffichage limité aux 50 premières catégories sur {total_groupes}."
        # Renvoie l'opération, la colonne mesurée, le groupe et les résultats.
        return f"{operation}({colonne}) par {groupe_par} :\n{texte}"
    # Convertit les erreurs de type ou de calcul attendues en message lisible.
    except (TypeError, ValueError) as erreur:
        return f"Erreur pendant le calcul de {operation}({colonne}) : {erreur}"


# Enregistre la recherche documentaire comme outil MCP ; son implémentation se trouve dans rag.py.
@mcp.tool()
# requete est la question de recherche ; k est le nombre maximum de passages souhaités.
def chercher_documentation(requete: str, k: int = 4) -> list[dict]:
    """Recherche les passages les plus pertinents dans les PDF et textes de data/corpus.
    La requête peut être en français ou en anglais. Renvoie des passages accompagnés
    de leur fichier source et de leur page. k doit être compris entre 1 et 10.
    """
    # Vérifie le type et limite le nombre de résultats pour borner la réponse.
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 10:
        return [{"erreur": "k doit être un entier compris entre 1 et 10."}]
    # Importe la recherche au moment où l'outil est appelé, pas au démarrage du serveur.
    try:
        # Quand le serveur est lancé avec python src/mcp_server.py, src/ est dans le chemin Python.
        from rag import chercher
    except ImportError:
        # Chemin de secours si le module est importé depuis la racine du projet.
        from src.rag import chercher
    # Délègue la recherche sémantique au module RAG et renvoie ses passages avec leurs sources.
    try:
        return chercher(requete, k=k)
    except (FileNotFoundError, RuntimeError, ValueError) as erreur:
        # Retourne les problèmes d'index ou de requête à l'agent comme messages lisibles.
        return [{"erreur": str(erreur)}]


# Ce bloc ne s'exécute que si ce fichier est lancé directement, pas s'il est importé.
if __name__ == "__main__":
    # Démarre le serveur MCP en stdio pour que le client lui envoie ses demandes.
    mcp.run()
