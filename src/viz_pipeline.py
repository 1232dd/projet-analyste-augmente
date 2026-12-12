"""Pipeline autonome de recommandation et génération de graphiques Plotly."""

import ast
import html
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from pydantic import BeforeValidator, BaseModel, Field

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from llm import get_llm  # noqa: E402
from sortie import structurer  # noqa: E402

TAILLE_RESUME = 10
TypeGraphique = Literal[
    "bar", "line", "scatter", "histogram", "box", "pie", "violin", "area",
]
TYPES_GRAPHIQUES = {
    "bar", "line", "scatter", "histogram", "box", "pie", "violin", "area",
}
MOTS_CLES_PLOTLY = {
    "x", "y", "color", "title", "nbins", "barmode", "orientation",
    "names", "values", "hole", "facet_row", "facet_col", "log_x", "log_y",
    "histnorm",
}

_ALIAS_TYPES_GRAPHIQUES = {
    "barres": "bar",
    "diagramme en barres": "bar",
    "ligne": "line",
    "courbe": "line",
    "nuage de points": "scatter",
    "histogramme": "histogram",
    "boite a moustaches": "box",
    "camembert": "pie",
    "diagramme circulaire": "pie",
    "violon": "violin",
    "aire": "area",
}


def _normaliser_type_graphique(valeur: object) -> object:
    """Convertit les libellés français courants en identifiants Plotly."""
    if not isinstance(valeur, str):
        return valeur
    libelle = unicodedata.normalize("NFKD", valeur.strip().casefold())
    libelle = "".join(caractere for caractere in libelle if not unicodedata.combining(caractere))
    return _ALIAS_TYPES_GRAPHIQUES.get(libelle, libelle)


def _normaliser_texte(texte: str) -> str:
    texte = unicodedata.normalize("NFKD", texte.casefold())
    texte = "".join(caractere for caractere in texte if not unicodedata.combining(caractere))
    return " ".join(texte.split())


def _demande_en_pourcentage(demande: str) -> bool:
    texte = _normaliser_texte(demande)
    return "pourcent" in texte or "percent" in texte


TypeGraphiqueValide = Annotated[TypeGraphique, BeforeValidator(_normaliser_type_graphique)]


class Graphique(BaseModel):
    """Description structurée d'un graphique recommandé par le LLM."""

    type: TypeGraphiqueValide = Field(
        description="Type unique de graphique parmi les options autorisées"
    )
    x: str = Field(description="Nom exact d'une colonne utilisée sur l'axe x ou comme catégorie")
    y: str | None = Field(default=None, description="Nom exact d'une colonne numérique, si nécessaire")
    couleur: str | None = Field(default=None, description="Nom exact d'une colonne pour distinguer les séries")
    histnorm: Literal["percent"] | None = Field(
        default=None,
        description="Utiliser 'percent' pour afficher les effectifs d'un histogramme en pourcentage.",
    )
    agregation: Literal["moyenne"] | None = Field(
        default=None,
        description="Calculer la moyenne d'une colonne binaire par catégorie pour obtenir un taux.",
    )
    titre: str = Field(description="Titre court qui décrit exactement le graphique")
    justification: str = Field(description="Une phrase expliquant pourquoi ce graphique répond à la demande")


class Recommandation(BaseModel):
    """Recommandation JSON validée avant la génération de code."""

    raisonnement: str = Field(description="Justification concise des choix de graphiques")
    graphiques: list[Graphique] = Field(
        description="Liste de graphiques ; chaque élément doit inclure tous ses champs, notamment justification",
        min_length=1,
        max_length=4,
    )


def resumer(df: pd.DataFrame, max_lignes: int = TAILLE_RESUME) -> str:
    """Construit un résumé compact du schéma, des statistiques et d'un petit échantillon."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df doit être un DataFrame pandas.")
    if df.empty:
        raise ValueError("Impossible de visualiser un dataset vide.")
    if not isinstance(max_lignes, int) or isinstance(max_lignes, bool) or not 1 <= max_lignes <= 20:
        raise ValueError("max_lignes doit être un entier compris entre 1 et 20.")

    lignes = [
        f"Dimensions : {len(df)} lignes, {len(df.columns)} colonnes.",
        "Les colonnes numériques avec au plus 20 valeurs distinctes sont décrites comme "
        "des catégories codées, pas comme des mesures continues.",
        "Schéma et aperçu statistique :",
    ]
    for colonne in df.columns:
        serie = df[colonne]
        uniques = serie.nunique(dropna=True)
        details = f"- {colonne} : type={serie.dtype}, valeurs manquantes={serie.isna().sum()}"
        if pd.api.types.is_numeric_dtype(serie) and uniques > 20:
            details += (
                f", moyenne={serie.mean():.3g}, médiane={serie.median():.3g},"
                f" min={serie.min():.3g}, max={serie.max():.3g}"
            )
        else:
            frequences = serie.value_counts(dropna=False).head(5).to_dict()
            details += f", valeurs fréquentes={frequences}"
        lignes.append(details)

    lignes.extend([
        f"Échantillon limité à {min(max_lignes, len(df))} lignes :",
        df.head(max_lignes).to_string(index=False, max_cols=20),
    ])
    return "\n".join(lignes)


def _normaliser_colonnes(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise les espaces des colonnes sur une copie sans modifier le DataFrame d'origine."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df doit être un DataFrame pandas.")
    resultat = df.copy()
    colonnes = [" ".join(str(colonne).split()) for colonne in resultat.columns]
    if len(set(colonnes)) != len(colonnes):
        raise ValueError("Des noms de colonnes deviennent identiques après nettoyage des espaces.")
    resultat.columns = colonnes
    return resultat


def recommander(
    llm,
    resume: str,
    demande: str,
    erreur: str | None = None,
    recommandation_precedente: Recommandation | None = None,
) -> Recommandation:
    """Demande au LLM une recommandation de graphiques validée par Pydantic."""
    consigne = (
        "Tu es un spécialiste de la visualisation de données. À partir du résumé (pas de "
        "données brutes complètes) et de la demande, recommande de 1 à 4 graphiques utiles.\n"
        "Pour chaque graphique, donne un type autorisé, les noms exacts des colonnes, un titre "
        "et une justification concise. Choisis des graphiques lisibles et adaptés aux types "
        "de colonnes. Les colonnes binaires ou numériques avec peu de valeurs distinctes sont "
        "des catégories, jamais une mesure y. Si la demande porte sur le nombre de lignes par "
        "catégorie, choisis un histogramme avec x égal à la catégorie et y absent. Pour un "
        "camembert, x désigne la catégorie et y la valeur numérique. Si la demande porte sur "
        "les pourcentages des effectifs, indique histnorm='percent' pour l'histogramme.\n\n"
        "Pour un taux calculé à partir d'une colonne binaire (0/1), recommande un graphique "
        "bar avec la catégorie en x, la colonne binaire en y et agregation='moyenne'.\n\n"
        f"Demande : {demande}\n\nRésumé du dataset :\n{resume}"
    )
    if erreur is not None:
        consigne += (
            "\n\nLa recommandation précédente n'était pas valide. Corrige-la en respectant "
            "cette erreur, et vérifie particulièrement les noms de colonnes et les types :\n"
            f"{erreur}"
        )
        if recommandation_precedente is not None:
            consigne += (
                "\n\nRecommandation précédente à corriger :\n"
                f"{recommandation_precedente.model_dump_json(indent=2)}"
            )
    recommandation = structurer(llm, Recommandation, consigne)
    graphiques = []
    pourcentage_demande = _demande_en_pourcentage(demande)
    for graphique in recommandation.graphiques:
        if graphique.type == "bar" and graphique.y is None:
            # Plotly Express bar sans y ne compte pas les catégories ; histogramme, oui.
            graphique = Graphique(
                type="histogram",
                x=graphique.x,
                y=None,
                couleur=graphique.couleur,
                histnorm=graphique.histnorm,
                titre=graphique.titre,
                justification=graphique.justification,
            )
        if (
            pourcentage_demande
            and graphique.type == "histogram"
            and graphique.y is None
        ):
            graphique = graphique.model_copy(update={"histnorm": "percent"})
        graphiques.append(graphique)
    return Recommandation(
        raisonnement=recommandation.raisonnement,
        graphiques=graphiques,
    )


def _valider_recommandation(df: pd.DataFrame, reco: Recommandation) -> None:
    """Vérifie que la recommandation utilise des colonnes réellement présentes."""
    if not reco.graphiques:
        raise ValueError("La recommandation ne contient aucun graphique.")

    for graphique in reco.graphiques:
        if graphique.histnorm is not None and graphique.type != "histogram":
            raise ValueError("`histnorm` ne peut être utilisé que pour un histogramme.")
        if graphique.agregation is not None and graphique.type != "bar":
            raise ValueError("L'agrégation moyenne nécessite un graphique en barres.")
        if graphique.type not in TYPES_GRAPHIQUES:
            raise ValueError(f"Type de graphique non autorisé : {graphique.type}.")
        colonnes_demandees = [graphique.x, graphique.y, graphique.couleur]
        inconnues = [
            colonne for colonne in colonnes_demandees
            if colonne is not None and colonne not in df.columns
        ]
        if inconnues:
            raise ValueError(
                f"Colonne(s) absente(s) pour le graphique « {graphique.titre} » : "
                + ", ".join(inconnues)
            )
        if graphique.agregation == "moyenne":
            if graphique.y is None or graphique.x == graphique.y:
                raise ValueError("L'agrégation moyenne nécessite une catégorie x et une colonne binaire y distinctes.")
            serie = df[graphique.y].dropna()
            valeurs = set(serie.unique())
            if (
                not pd.api.types.is_numeric_dtype(serie)
                or not valeurs
                or not valeurs.issubset({0, 1})
            ):
                raise ValueError(
                    f"La colonne « {graphique.y} » doit être binaire et codée avec 0 et 1 "
                    "pour calculer un taux."
                )
            nombre_categories = df[graphique.x].nunique(dropna=True)
            if not 2 <= nombre_categories <= 20:
                raise ValueError(
                    f"La catégorie « {graphique.x} » doit contenir entre 2 et 20 valeurs distinctes."
                )
        elif graphique.y is not None and df[graphique.y].nunique(dropna=True) <= 20:
            raise ValueError(
                f"La colonne « {graphique.y} » a au plus 20 valeurs distinctes et semble "
                "être une catégorie codée ; choisissez-la plutôt comme x ou couleur, "
                "et utilisez une véritable mesure numérique en y."
            )
        if graphique.type in {"line", "scatter", "box", "violin", "area", "pie"} and graphique.y is None:
            raise ValueError(f"Le graphique {graphique.type} nécessite une colonne y.")


def _adapter_recommandation_pourcentages(
    df: pd.DataFrame,
    demande: str,
    recommandation: Recommandation,
) -> Recommandation:
    """Convertit les propositions de décompte en histogrammes de pourcentages."""
    if not _demande_en_pourcentage(demande):
        return recommandation

    demande_normalisee = _normaliser_texte(demande)
    graphiques = []
    for graphique in recommandation.graphiques:
        if graphique.agregation is not None:
            graphiques.append(graphique)
            continue
        if (
            graphique.x not in df.columns
            or (graphique.y is not None and graphique.y not in df.columns)
        ):
            graphiques.append(graphique)
            continue

        if graphique.y is None:
            colonne_categorie = graphique.x
        elif df[graphique.y].nunique(dropna=True) <= 20:
            candidats = [graphique.x, graphique.y]
            colonnes_mentionnees = [
                colonne for colonne in candidats
                if re.search(
                    rf"(?<!\w){re.escape(_normaliser_texte(colonne))}(?!\w)",
                    demande_normalisee,
                )
            ]
            if colonnes_mentionnees:
                colonne_categorie = colonnes_mentionnees[0]
            elif df[graphique.x].nunique(dropna=True) <= 20:
                colonne_categorie = graphique.x
            else:
                colonne_categorie = graphique.y
        else:
            graphiques.append(graphique)
            continue

        graphiques.append(Graphique(
            type="histogram",
            x=colonne_categorie,
            y=None,
            couleur=None,
            histnorm="percent",
            titre=graphique.titre,
            justification=graphique.justification,
        ))

    return Recommandation(
        raisonnement=recommandation.raisonnement,
        graphiques=graphiques,
    )


def _adapter_recommandation_taux_binaire(
    df: pd.DataFrame,
    demande: str,
    recommandation: Recommandation,
) -> Recommandation:
    """Convertit une demande de taux binaire par catégorie en moyenne agrégée."""
    texte = _normaliser_texte(demande)
    if not (
        any(mot in texte for mot in ("taux", "proportion", "pourcent", "percent", "moyenne"))
        and any(mot in texte for mot in ("churn", "resili", "attrition"))
    ):
        return recommandation

    def est_mentionnee(colonne: str) -> bool:
        nom = _normaliser_texte(colonne)
        return bool(re.search(rf"(?<!\w){re.escape(nom)}(?!\w)", texte))

    colonnes_binaires = [
        colonne
        for colonne in df.columns
        if est_mentionnee(colonne)
        and pd.api.types.is_numeric_dtype(df[colonne])
        and set(df[colonne].dropna().unique()).issubset({0, 1})
        and df[colonne].notna().any()
    ]
    colonne_cible = next(
        (
            colonne
            for colonne in colonnes_binaires
            if any(mot in _normaliser_texte(colonne) for mot in ("churn", "resili", "attrition"))
        ),
        colonnes_binaires[0] if len(colonnes_binaires) == 1 else None,
    )
    if colonne_cible is None:
        return recommandation

    colonnes_groupe = [
        colonne
        for colonne in df.columns
        if colonne != colonne_cible
        and est_mentionnee(colonne)
        and 2 <= df[colonne].nunique(dropna=True) <= 20
    ]
    if not colonnes_groupe:
        return recommandation

    colonne_groupe = next(
        (
            graphique.x
            for graphique in recommandation.graphiques
            if graphique.x in colonnes_groupe
        ),
        colonnes_groupe[0],
    )
    titre = next(
        (
            graphique.titre
            for graphique in recommandation.graphiques
            if graphique.titre
        ),
        f"Taux de {colonne_cible} par {colonne_groupe}",
    )
    graphique = Graphique(
        type="bar",
        x=colonne_groupe,
        y=colonne_cible,
        agregation="moyenne",
        titre=titre,
        justification=(
            f"La moyenne de {colonne_cible} donne le taux de valeur 1 "
            f"pour chaque catégorie de {colonne_groupe}."
        ),
    )
    return Recommandation(
        raisonnement="Le taux est calculé par la moyenne de la colonne binaire dans chaque groupe.",
        graphiques=[graphique],
    )


def generer_code(
    llm,
    resume: str,
    reco: Recommandation,
    erreur: str | None = None,
    code_precedent: str | None = None,
) -> str:
    """Génère du code Plotly limité aux appels autorisés ; peut recevoir une erreur à réparer."""
    schema_recommandation = reco.model_dump_json(indent=2)
    consigne = (
        "Génère le code Python nécessaire pour les graphiques recommandés.\n"
        "Réponds uniquement avec un bloc ```python contenant exactement une affectation "
        "`figures = [...]`. Chaque élément doit correspondre, dans le même ordre, à un "
        "graphique recommandé : reprends exactement son type, ses colonnes x/y/couleur et "
        "son titre, ainsi que histnorm lorsqu'il est défini, sans ajouter ni remplacer de colonnes. "
        "Chaque élément doit être un appel "
        "`px.<type>(df, ...)` ; "
        "n'utilise que les fonctions bar, line, scatter, histogram, box, pie, violin ou area.\n"
        "Utilise uniquement df comme premier argument et des mots-clés autorisés : x, y, color, "
        "title, nbins, barmode, orientation, names, values, hole, facet_row, facet_col, log_x, log_y, "
        "histnorm. "
        "Toutes les valeurs de mots-clés doivent être des constantes texte, nombres, booléens "
        "ou None. N'ajoute aucun import, autre variable, fonction, commentaire ou instruction. "
        "Pour un graphique pie, utilise names pour la catégorie x et values pour la mesure y. "
        "Pour un histogramme dont histnorm vaut percent, reprends exactement cette valeur.\n\n"
        "Si agregation vaut 'moyenne', produis un appel px.bar avec x et y exactement comme "
        "indiqués ; le pipeline calcule la moyenne par catégorie avant l'exécution.\n\n"
        f"Résumé du dataset :\n{resume}\n\n"
        f"Recommandation JSON à exploiter :\n{schema_recommandation}"
    )
    if erreur is not None:
        consigne += (
            "\n\nLe code précédent a échoué. Corrige-le en tenant compte de cette erreur."
            f"\nErreur :\n{erreur}\n\nCode précédent :\n{code_precedent or '(aucun)'}"
        )

    reponse = llm.invoke(consigne)
    contenu = reponse.content
    if not isinstance(contenu, str):
        raise ValueError("Le LLM n'a pas renvoyé une réponse texte pour le code Plotly.")
    return contenu


def extraire_code(texte: str) -> str:
    """Extrait le premier bloc de code Python délimité par des backticks."""
    correspondance = re.search(r"```(?:python|py)\s*(.*?)```", texte, flags=re.IGNORECASE | re.DOTALL)
    if correspondance is None:
        raise ValueError("Aucun bloc de code ```python ... ``` n'a été trouvé.")
    code = correspondance.group(1).strip()
    if not code:
        raise ValueError("Le bloc de code Python est vide.")
    return code


def _verifier_ast(code: str) -> str | None:
    """Autorise une unique liste d'appels Plotly Express construite avec des constantes."""
    try:
        arbre = ast.parse(code, mode="exec")
    except SyntaxError as erreur:
        return f"SyntaxError: {erreur.msg} (ligne {erreur.lineno})."

    if len(arbre.body) != 1 or not isinstance(arbre.body[0], ast.Assign):
        return "Code refusé : seule l'affectation `figures = [...]` est autorisée."
    affectation = arbre.body[0]
    if (
        len(affectation.targets) != 1
        or not isinstance(affectation.targets[0], ast.Name)
        or affectation.targets[0].id != "figures"
        or not isinstance(affectation.value, ast.List)
    ):
        return "Code refusé : le résultat doit être une liste affectée à `figures`."

    graphiques = affectation.value.elts
    if not 1 <= len(graphiques) <= 4:
        return "Code refusé : il faut produire entre 1 et 4 graphiques."

    noms_autorises = {"df", "px", "figures"}
    for noeud in ast.walk(arbre):
        if isinstance(noeud, ast.Name) and noeud.id not in noms_autorises:
            return f"Code refusé : le nom `{noeud.id}` n'est pas autorisé."
        if isinstance(noeud, ast.Attribute):
            if not (
                isinstance(noeud.value, ast.Name)
                and noeud.value.id == "px"
                and noeud.attr in TYPES_GRAPHIQUES
            ):
                return "Code refusé : seuls les graphiques Plotly Express autorisés sont permis."
        if isinstance(noeud, ast.Call):
            fonction = noeud.func
            if not (
                isinstance(fonction, ast.Attribute)
                and isinstance(fonction.value, ast.Name)
                and fonction.value.id == "px"
                and fonction.attr in TYPES_GRAPHIQUES
            ):
                return "Code refusé : seul un appel à un graphique Plotly Express est permis."
            if len(noeud.args) != 1 or not isinstance(noeud.args[0], ast.Name) or noeud.args[0].id != "df":
                return "Code refusé : chaque graphique doit utiliser df comme unique argument positionnel."
            vus = set()
            for mot_cle in noeud.keywords:
                if (
                    mot_cle.arg is None
                    or mot_cle.arg not in MOTS_CLES_PLOTLY
                    or mot_cle.arg in vus
                    or not isinstance(mot_cle.value, ast.Constant)
                ):
                    return "Code refusé : mot-clé ou valeur non autorisés dans l'appel Plotly."
                vus.add(mot_cle.arg)
                if mot_cle.arg in {"x", "y", "color", "names", "values", "facet_row", "facet_col"}:
                    valeur = mot_cle.value.value
                    if valeur is not None and not isinstance(valeur, str):
                        return f"Code refusé : `{mot_cle.arg}` doit désigner un nom de colonne texte."
                if mot_cle.arg == "histnorm" and mot_cle.value.value != "percent":
                    return "Code refusé : `histnorm` doit être égal à 'percent'."

        types_autorises = (
            ast.Module, ast.Assign, ast.Name, ast.Load, ast.Store, ast.List,
            ast.Call, ast.Attribute, ast.keyword, ast.Constant,
        )
        if not isinstance(noeud, types_autorises):
            return f"Code refusé : syntaxe non autorisée ({type(noeud).__name__})."

    return None


def _verifier_code_recommandation(code: str, reco: Recommandation) -> str | None:
    """Vérifie que le code généré utilise vraiment les graphiques et colonnes recommandés."""
    arbre = ast.parse(code, mode="exec")
    appels = arbre.body[0].value.elts
    if len(appels) != len(reco.graphiques):
        return "Le nombre de graphiques générés ne correspond pas à la recommandation."

    for appel, graphique in zip(appels, reco.graphiques):
        if appel.func.attr != graphique.type:
            return f"Le type généré doit être {graphique.type}, comme dans la recommandation."

        valeurs = {
            mot_cle.arg: mot_cle.value.value
            for mot_cle in appel.keywords
            if isinstance(mot_cle.value, ast.Constant)
        }
        colonnes_attendues = {
            ("names" if graphique.type == "pie" else "x"): graphique.x,
            ("values" if graphique.type == "pie" else "y"): graphique.y,
            "color": graphique.couleur,
            "title": graphique.titre,
            "histnorm": graphique.histnorm,
        }
        for mot_cle, valeur_attendue in colonnes_attendues.items():
            valeur_generee = valeurs.get(mot_cle)
            if valeur_generee != valeur_attendue:
                return (
                    f"Le mot-clé {mot_cle} doit reprendre exactement la valeur "
                    f"{valeur_attendue!r} de la recommandation."
                )
    return None


def _completer_options_recommandation(code: str, reco: Recommandation) -> str:
    """Ajoute au code Plotly les options demandées mais omises par le LLM."""
    arbre = ast.parse(code, mode="exec")
    if len(arbre.body) != 1 or not isinstance(arbre.body[0], ast.Assign):
        return code
    valeur = arbre.body[0].value
    if not isinstance(valeur, ast.List) or len(valeur.elts) != len(reco.graphiques):
        return code

    modifie = False
    for appel, graphique in zip(valeur.elts, reco.graphiques):
        if (
            graphique.type != "histogram"
            or graphique.histnorm is None
            or not isinstance(appel, ast.Call)
            or not isinstance(appel.func, ast.Attribute)
            or appel.func.attr != "histogram"
            or any(mot_cle.arg == "histnorm" for mot_cle in appel.keywords)
        ):
            continue
        appel.keywords.append(
            ast.keyword(arg="histnorm", value=ast.Constant(value=graphique.histnorm))
        )
        modifie = True

    if not modifie:
        return code
    return ast.unparse(ast.fix_missing_locations(arbre))


def executer_isole(
    code: str,
    df: pd.DataFrame,
    recommandation: Recommandation | None = None,
) -> tuple[list[go.Figure] | None, str | None]:
    """Exécute uniquement une liste validée d'appels Plotly Express."""
    erreur_ast = _verifier_ast(code)
    if erreur_ast is not None:
        return None, erreur_ast

    df_execution = df.copy()
    graphiques_agreges = (
        [
            graphique
            for graphique in recommandation.graphiques
            if graphique.agregation == "moyenne"
        ]
        if recommandation is not None
        else []
    )
    if graphiques_agreges:
        if len(graphiques_agreges) != 1 or len(recommandation.graphiques) != 1:
            return None, "Une agrégation moyenne doit être le seul graphique de la recommandation."
        graphique_agrege = graphiques_agreges[0]
        df_execution = (
            df_execution.groupby(
                graphique_agrege.x,
                dropna=False,
                as_index=False,
            )[graphique_agrege.y]
            .mean()
        )
        df_execution[graphique_agrege.y] *= 100
        df_execution[graphique_agrege.x] = df_execution[graphique_agrege.x].astype(str)

    # L'AST interdit les imports et appels arbitraires ; le namespace ne contient aucun builtin.
    espace = {"df": df_execution, "px": px, "figures": None}
    try:
        exec(compile(code, "<code_plotly_genere>", "exec"), {"__builtins__": {}}, espace)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as erreur:
        return None, f"{type(erreur).__name__}: {erreur}"

    figures = espace["figures"]
    if (
        not isinstance(figures, list)
        or not 1 <= len(figures) <= 4
        or any(not isinstance(figure, go.Figure) for figure in figures)
    ):
        return None, "Erreur : le code doit produire une liste de 1 à 4 figures Plotly."
    for figure in figures:
        if any(
            trace.type == "histogram" and trace.histnorm == "percent"
            for trace in figure.data
        ):
            figure.update_yaxes(title_text="Pourcentage (%)", ticksuffix="%")
        elif graphiques_agreges:
            figure.update_yaxes(
                title_text="Taux de résiliation (%)",
                ticksuffix="%",
                range=[0, 100],
            )
    return figures, None


def pipeline(
    df: pd.DataFrame,
    demande: str,
    llm=None,
    max_essais: int = 3,
) -> tuple[list[go.Figure], list[str], str]:
    """Résumé → recommandation → code contrôlé → réparation bornée."""
    if not isinstance(demande, str) or not demande.strip():
        raise ValueError("La demande de visualisation ne peut pas être vide.")
    if not isinstance(max_essais, int) or isinstance(max_essais, bool) or not 1 <= max_essais <= 3:
        raise ValueError("max_essais doit être un entier compris entre 1 et 3.")
    df = _normaliser_colonnes(df)
    llm = llm or get_llm()

    debut_pipeline = time.perf_counter()
    debut_resume = time.perf_counter()
    resume = resumer(df)
    journal = [f"Résumé du dataset : {time.perf_counter() - debut_resume:.3f} s"]
    recommandation = None
    recommandation_precedente = None
    erreur_recommandation = None
    for numero_essai in range(1, max_essais + 1):
        debut_recommandation = time.perf_counter()
        try:
            recommandation = recommander(
                llm,
                resume,
                demande,
                erreur=erreur_recommandation,
                recommandation_precedente=recommandation_precedente,
            )
            recommandation = _adapter_recommandation_pourcentages(
                df,
                demande,
                recommandation,
            )
            recommandation = _adapter_recommandation_taux_binaire(
                df,
                demande,
                recommandation,
            )
            _valider_recommandation(df, recommandation)
            journal.append(
                f"Recommandation validée à l'essai {numero_essai} "
                f"({time.perf_counter() - debut_recommandation:.3f} s)."
            )
            break
        except ValueError as erreur:
            erreur_recommandation = str(erreur)
            journal.append(
                f"Recommandation {numero_essai} refusée — {erreur_recommandation} "
                f"({time.perf_counter() - debut_recommandation:.3f} s)"
            )
            if recommandation is not None:
                recommandation_precedente = recommandation
            recommandation = None
    if recommandation is None:
        journal.append(
            f"Aucune recommandation valide après {max_essais} essai(s) ; "
            "aucun graphique n'a été produit."
        )
        journal.append(f"Temps total du pipeline : {time.perf_counter() - debut_pipeline:.3f} s")
        return [], journal, ""

    code_precedent = None
    dernier_code = ""
    derniere_erreur = None
    for numero_essai in range(1, max_essais + 1):
        debut_generation = time.perf_counter()
        texte_genere = generer_code(
            llm,
            resume,
            recommandation,
            erreur=derniere_erreur,
            code_precedent=code_precedent,
        )
        journal.append(
            f"Essai {numero_essai} : génération du code LLM "
            f"({time.perf_counter() - debut_generation:.3f} s)."
        )
        try:
            code = extraire_code(texte_genere)
        except ValueError as erreur:
            dernier_code = texte_genere
            derniere_erreur = str(erreur)
            code_precedent = texte_genere
            journal.append(f"Essai {numero_essai} : extraction refusée — {derniere_erreur}")
            continue

        debut_validation = time.perf_counter()
        erreur_code = _verifier_ast(code)
        if erreur_code is None:
            code = _completer_options_recommandation(code, recommandation)
        dernier_code = code
        journal.append(f"Essai {numero_essai} — code généré :\n{code}")
        if erreur_code is not None:
            figures, erreur_execution = None, erreur_code
        else:
            erreur_conformite = _verifier_code_recommandation(code, recommandation)
            if erreur_conformite is not None:
                figures, erreur_execution = None, erreur_conformite
            else:
                figures, erreur_execution = executer_isole(code, df, recommandation)
        journal.append(
            f"Essai {numero_essai} : validation AST et exécution "
            f"({time.perf_counter() - debut_validation:.3f} s)."
        )
        if erreur_execution is None:
            journal.append(f"Essai {numero_essai} : exécution réussie.")
            journal.append(f"Temps total du pipeline : {time.perf_counter() - debut_pipeline:.3f} s")
            return figures or [], journal, dernier_code

        derniere_erreur = erreur_execution
        code_precedent = code
        journal.append(f"Essai {numero_essai} : erreur — {erreur_execution}")

    journal.append(f"Échec après {max_essais} essai(s) ; aucun graphique n'a été produit.")
    journal.append(f"Temps total du pipeline : {time.perf_counter() - debut_pipeline:.3f} s")
    return [], journal, dernier_code


def exporter_dashboard(
    figures: list[go.Figure],
    chemin: str = "dashboard.html",
    titre: str = "Dashboard",
) -> str:
    """Écrit plusieurs figures Plotly dans un fichier HTML autonome."""
    if not figures:
        raise ValueError("Le dashboard doit contenir au moins une figure.")
    if any(not isinstance(figure, go.Figure) for figure in figures):
        raise TypeError("Toutes les entrées doivent être des figures Plotly.")

    destination = Path(chemin)
    if not destination.is_absolute():
        destination = SRC.parent / destination
    destination.parent.mkdir(parents=True, exist_ok=True)

    blocs = []
    for index, figure in enumerate(figures):
        blocs.append(
            pio.to_html(
                figure,
                full_html=False,
                include_plotlyjs=True if index == 0 else False,
            )
        )

    page = (
        "<!doctype html><html lang=\"fr\"><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(titre)}</title></head><body>"
        f"<h1>{html.escape(titre)}</h1>{''.join(blocs)}</body></html>"
    )
    destination.write_text(page, encoding="utf-8")
    return str(destination)
