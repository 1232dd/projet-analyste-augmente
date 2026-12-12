"""Graphe LangGraph de l'assistant, avec routage, agents MCP et mémoire."""

import sys
import time
import math
from collections import Counter
from uuid import uuid4
from pathlib import Path
from typing import Annotated, Literal, NotRequired, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AnyMessage, RemoveMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, Field
import plotly.io as pio

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from dataset import charger_dataset  # noqa: E402
from llm import get_llm  # noqa: E402
from sortie import structurer  # noqa: E402
from viz_pipeline import exporter_dashboard, pipeline as visualiser  # noqa: E402

if sys.platform == "win32":
    # Sous Windows/Jupyter, le client MCP peut exiger un stderr avec un descripteur de fichier.
    try:
        sys.stderr.fileno()
    except (AttributeError, OSError):
        sys.stderr = open(SRC.parent / "mcp_stderr.log", "a", encoding="utf-8")

CLIENT_MCP = MultiServerMCPClient({
    "analyste": {
        "command": sys.executable,
        "args": [str(SRC / "mcp_server.py")],
        "transport": "stdio",
    },
})


class Route(BaseModel):
    """Décision structurée produite par le routeur."""

    raisonnement: str = Field(
        description="Justification concise, en une ou deux phrases, du choix de branche."
    )
    destination: Literal["documentation", "analyse", "visualisation"]


class EtatAssistant(TypedDict):
    """Données qui circulent entre les nœuds du graphe."""

    messages: Annotated[list[AnyMessage], add_messages]
    destination: NotRequired[Literal["documentation", "analyse", "visualisation"]]
    raisonnement_route: NotRequired[str]
    figures: NotRequired[list[str]]
    code: NotRequired[str]
    journal: NotRequired[list[str]]
    timings: NotRequired[list[str]]
    dashboard: NotRequired[str | None]
    action_validation: NotRequired[Literal["valider", "modifier"]]
    remarque_validation: NotRequired[str]
    message_validation: NotRequired[str]


def _ajouter_duree(timings: list[str], etape: str, debut: float) -> list[str]:
    return [*timings, f"{etape} : {time.perf_counter() - debut:.3f} s"]


def _texte_message(message: AnyMessage) -> str:
    """Convertit le contenu d'un message LangChain en texte."""
    contenu = message.content
    if isinstance(contenu, str):
        return contenu
    if isinstance(contenu, list):
        parties = []
        for partie in contenu:
            if isinstance(partie, dict):
                texte = partie.get("text")
                if texte:
                    parties.append(str(texte))
            else:
                parties.append(str(partie))
        return "\n".join(parties)
    return str(contenu)


def _formater_nombre(valeur: float) -> str:
    return f"{valeur:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def _nombre(valeur: object) -> float | None:
    try:
        resultat = float(valeur)
    except (TypeError, ValueError):
        return None
    return resultat if math.isfinite(resultat) else None


def _reponse_ecrite_graphiques(figures: list) -> str:
    """Rédige un commentaire bref à partir des valeurs déjà présentes dans les figures."""
    explications = []
    for figure in figures:
        titre = figure.layout.title.text or "Graphique"
        axe_x = figure.layout.xaxis.title.text or "catégories"
        axe_y = figure.layout.yaxis.title.text or "valeurs"
        valeurs_barres = []
        valeurs_camembert = []
        valeurs_histogramme = []

        for trace in figure.data:
            if trace.type == "bar":
                categories = list(trace.x) if trace.x is not None else []
                valeurs = list(trace.y) if trace.y is not None else []
                for categorie, valeur in zip(categories, valeurs):
                    nombre = _nombre(valeur)
                    if nombre is not None:
                        libelle = str(categorie)
                        if len(figure.data) > 1 and trace.name:
                            libelle += f" ({trace.name})"
                        valeurs_barres.append((libelle, nombre))
            elif trace.type == "pie":
                categories = list(trace.labels) if trace.labels is not None else []
                valeurs = list(trace.values) if trace.values is not None else []
                for categorie, valeur in zip(categories, valeurs):
                    nombre = _nombre(valeur)
                    if nombre is not None:
                        valeurs_camembert.append((str(categorie), nombre))
            elif trace.type == "histogram" and trace.y is None and trace.x is not None:
                valeurs_histogramme.extend(
                    valeur for valeur in trace.x
                    if valeur is not None
                    and not (isinstance(valeur, float) and math.isnan(valeur))
                )

        if valeurs_barres:
            plus_haut = max(valeurs_barres, key=lambda paire: paire[1])
            plus_bas = min(valeurs_barres, key=lambda paire: paire[1])
            unite = " %" if "%" in axe_y else ""
            if plus_haut[0] == plus_bas[0]:
                details = (
                    f"La valeur pour {axe_x} = {plus_haut[0]} est "
                    f"{_formater_nombre(plus_haut[1])}{unite}."
                )
            else:
                details = (
                    f"La valeur la plus élevée est pour {axe_x} = {plus_haut[0]} "
                    f"({_formater_nombre(plus_haut[1])}{unite}) ; la plus faible est "
                    f"pour {axe_x} = {plus_bas[0]} "
                    f"({_formater_nombre(plus_bas[1])}{unite})."
                )
            explications.append(f"« {titre} » compare {axe_y} selon {axe_x}. {details}")
        elif valeurs_camembert:
            total = sum(valeur for _, valeur in valeurs_camembert)
            if total > 0:
                plus_grande = max(valeurs_camembert, key=lambda paire: paire[1])
                pourcentage = 100 * plus_grande[1] / total
                explications.append(
                    f"« {titre} » montre la répartition de {axe_x}. "
                    f"La part la plus importante est {plus_grande[0]} "
                    f"({_formater_nombre(pourcentage)} %)."
                )
        elif valeurs_histogramme:
            frequences = Counter(str(valeur) for valeur in valeurs_histogramme)
            categorie, effectif = frequences.most_common(1)[0]
            part = 100 * effectif / len(valeurs_histogramme)
            explications.append(
                f"« {titre} » montre la distribution de {axe_x} sur "
                f"{len(valeurs_histogramme)} observations. La valeur la plus fréquente "
                f"est {categorie} ({_formater_nombre(part)} %)."
            )
        else:
            explications.append(
                f"« {titre} » présente {axe_y} en fonction de {axe_x}. "
                "Les valeurs détaillées sont visibles sur le graphique."
            )

    return "\n\n".join(explications)


def _derniere_demande(messages: list[AnyMessage]) -> str:
    """Renvoie le dernier message utilisateur non vide."""
    for message in reversed(messages):
        if message.type == "human":
            demande = _texte_message(message).strip()
            if not demande:
                raise ValueError("La demande utilisateur est vide.")
            return demande
    raise ValueError("Aucune demande utilisateur à visualiser.")


def _interpreter_validation(reponse: object) -> tuple[Literal["valider", "modifier"], str]:
    """Valide la réponse reçue après la pause de validation humaine."""
    if not isinstance(reponse, dict):
        raise ValueError("La validation doit être un objet contenant action et remarque.")

    action = reponse.get("action")
    if action == "valider":
        return "valider", ""
    if action == "modifier":
        remarque = reponse.get("remarque")
        if not isinstance(remarque, str) or not remarque.strip():
            raise ValueError("Une remarque non vide est nécessaire pour demander une modification.")
        return "modifier", remarque.strip()
    raise ValueError("Action invalide : utilisez 'valider' ou 'modifier'.")


def _contexte_recent(messages: list[AnyMessage], nombre: int = 10) -> str:
    """Formate un nombre limité de messages pour donner du contexte au routeur."""
    extraits = []
    for message in messages[-nombre:]:
        texte = _texte_message(message).strip()
        if texte:
            role = {
                "human": "Utilisateur",
                "ai": "Assistant",
                "system": "Contexte",
            }.get(message.type, message.type)
            extraits.append(f"{role}: {texte[:1200]}")
    return "\n".join(extraits)


async def construire_graphe():
    """Charge les outils MCP, construit les nœuds et compile le graphe avec mémoire."""
    llm = get_llm()
    outils = {outil.name: outil for outil in await CLIENT_MCP.get_tools()}
    outils_requis = {"resumer_dataset", "statistiques", "chercher_documentation"}
    outils_absents = outils_requis.difference(outils)
    if outils_absents:
        raise RuntimeError(
            "Outils absents du serveur MCP : " + ", ".join(sorted(outils_absents))
        )

    agent_documentation = create_agent(
        llm,
        tools=[outils["chercher_documentation"]],
        system_prompt=(
            "Tu réponds aux questions documentaires en t'appuyant obligatoirement sur "
            "l'outil chercher_documentation. Cite le nom du fichier et le numéro de page "
            "pour chaque affirmation importante. Si les passages ne répondent pas à la "
            "question, dis-le clairement et n'invente aucune information."
        ),
        name="agent_documentation",
    )
    agent_analyse = create_agent(
        llm,
        tools=[outils["resumer_dataset"], outils["statistiques"]],
        system_prompt=(
            "Tu analyses le dataset télécom. Tout chiffre doit provenir d'un appel aux "
            "outils MCP ; ne calcule pas de résultat à partir de ta mémoire. Utilise "
            "resumer_dataset pour comprendre les colonnes et statistiques pour répondre. "
            "Signale les limites des données et n'invente pas de prévisions."
        ),
        name="agent_analyse",
    )

    async def resumer_historique(etat: EtatAssistant) -> dict:
        """Résume les anciens messages quand l'historique devient trop long."""
        messages = etat.get("messages", [])
        seuil_messages = 20
        messages_a_garder = 8
        if len(messages) <= seuil_messages:
            return {"timings": []}

        anciens_messages = messages[:-messages_a_garder]
        extraits = []
        for message in anciens_messages:
            texte = _texte_message(message).strip()
            if texte:
                extraits.append(f"{message.type}: {texte[:1200]}")

        if not extraits:
            return {"timings": []}

        debut_resume = time.perf_counter()
        resume = await llm.ainvoke(
            "Résume les faits et préférences utiles de cette conversation en quelques "
            "phrases. Garde le sujet, les choix déjà faits et les éléments nécessaires "
            "aux questions de suivi. N'ajoute aucune information.\n\n"
            + "\n".join(extraits)
        )
        ids_a_supprimer = [
            RemoveMessage(id=message.id)
            for message in anciens_messages
            if message.id is not None
        ]
        if not ids_a_supprimer:
            return {
                "timings": _ajouter_duree(
                    [],
                    "Résumé de l'historique LLM",
                    debut_resume,
                )
            }

        message_resume = SystemMessage(
            content="Résumé de la conversation précédente : " + _texte_message(resume)
        )
        return {
            "messages": ids_a_supprimer + [message_resume],
            "timings": _ajouter_duree(
                [],
                "Résumé de l'historique LLM",
                debut_resume,
            ),
        }

    async def router(etat: EtatAssistant) -> dict:
        """Classe la dernière demande en documentation, analyse ou visualisation."""
        messages = etat.get("messages", [])
        if not messages:
            raise ValueError("Le graphe doit recevoir au moins un message utilisateur.")

        consigne = (
            "Choisis la branche qui répond le mieux à la dernière demande de l'utilisateur.\n"
            "- documentation : question qui demande une information contenue dans les PDF ;\n"
            "- analyse : question chiffrée ou question sur les colonnes et les données ;\n"
            "- visualisation : demande de graphique ou de dashboard.\n"
            "La justification doit résumer brièvement les indices de la demande et la source "
            "à utiliser.\n\nConversation récente :\n"
            + _contexte_recent(messages)
        )
        debut_routage = time.perf_counter()
        route = structurer(llm, Route, consigne)
        return {
            "destination": route.destination,
            "raisonnement_route": route.raisonnement,
            "timings": _ajouter_duree(
                etat.get("timings", []),
                "Routage LLM",
                debut_routage,
            ),
        }

    async def documentation(etat: EtatAssistant) -> dict:
        """Lance l'agent RAG et conserve sa réponse finale dans l'historique."""
        debut_agent = time.perf_counter()
        resultat = await agent_documentation.ainvoke(
            {"messages": etat["messages"]},
            config={"recursion_limit": 8},
        )
        reponses = [
            message for message in resultat["messages"]
            if message.type == "ai" and not getattr(message, "tool_calls", [])
        ]
        if not reponses:
            raise RuntimeError("L'agent documentaire n'a pas produit de réponse finale.")
        return {
            "messages": [AIMessage(content=_texte_message(reponses[-1]))],
            "timings": _ajouter_duree(
                etat.get("timings", []),
                "Agent documentaire (LLM + MCP/RAG)",
                debut_agent,
            ),
        }

    async def analyse(etat: EtatAssistant) -> dict:
        """Lance l'agent ReAct d'analyse, borné à huit étapes de graphe."""
        debut_agent = time.perf_counter()
        resultat = await agent_analyse.ainvoke(
            {"messages": etat["messages"]},
            config={"recursion_limit": 8},
        )
        reponses = [
            message for message in resultat["messages"]
            if message.type == "ai" and not getattr(message, "tool_calls", [])
        ]
        if not reponses:
            raise RuntimeError("L'agent d'analyse n'a pas produit de réponse finale.")
        return {
            "messages": [AIMessage(content=_texte_message(reponses[-1]))],
            "timings": _ajouter_duree(
                etat.get("timings", []),
                "Agent d'analyse (LLM + MCP)",
                debut_agent,
            ),
        }

    def visualisation(etat: EtatAssistant) -> dict:
        """Génère les graphiques demandés et les conserve dans l'état du graphe."""
        demande = _derniere_demande(etat.get("messages", []))
        timings = list(etat.get("timings", []))
        debut_chargement = time.perf_counter()
        dataset = charger_dataset()
        timings = _ajouter_duree(timings, "Chargement CSV", debut_chargement)
        debut_pipeline = time.perf_counter()
        figures, journal, code = visualiser(
            dataset,
            demande,
            llm=llm,
        )
        timings = _ajouter_duree(timings, "Pipeline de visualisation", debut_pipeline)
        figures_json = [pio.to_json(figure, validate=True) for figure in figures]
        if figures:
            debut_reponse = time.perf_counter()
            reponse = _reponse_ecrite_graphiques(figures)
            timings = _ajouter_duree(timings, "Rédaction de la réponse", debut_reponse)
        else:
            reponse = (
                "Je n'ai pas pu générer de graphique après les tentatives de réparation. "
                "Le journal contient les erreurs rencontrées."
            )
        return {
            "figures": figures_json,
            "code": code,
            "journal": journal,
            "timings": timings,
            "dashboard": None,
            "remarque_validation": "",
            "message_validation": (
                "Examine les graphiques et le code. Valide pour exporter le dashboard, "
                "ou demande une modification en ajoutant une remarque."
            ),
            "messages": [AIMessage(content=reponse)],
        }

    def validation_humaine(etat: EtatAssistant) -> dict:
        """Suspend le graphe jusqu'à validation ou demande de modification."""
        figures = etat.get("figures", [])
        if not figures:
            raise ValueError("Aucun graphique à soumettre à la validation humaine.")
        decision, remarque = _interpreter_validation(
            interrupt({
                "type": "validation_visualisation",
                "message": etat.get(
                    "message_validation",
                    "Examine les graphiques et le code avant de continuer.",
                ),
                "figures": figures,
                "code": etat.get("code", ""),
                "journal": etat.get("journal", []),
                "timings": etat.get("timings", []),
            })
        )
        return {
            "action_validation": decision,
            "remarque_validation": remarque,
        }

    def regenerer_visualisation(etat: EtatAssistant) -> dict:
        """Régénère les graphiques en intégrant la remarque de validation."""
        remarque = etat.get("remarque_validation", "").strip()
        if not remarque:
            raise ValueError("Une remarque non vide est nécessaire pour régénérer les graphiques.")
        demande = (
            _derniere_demande(etat.get("messages", []))
            + "\n\nRemarque de validation à prendre en compte : "
            + remarque
        )
        timings = list(etat.get("timings", []))
        debut_chargement = time.perf_counter()
        dataset = charger_dataset()
        timings = _ajouter_duree(timings, "Chargement CSV (modification)", debut_chargement)
        debut_pipeline = time.perf_counter()
        figures, journal, code = visualiser(
            dataset,
            demande,
            llm=llm,
        )
        timings = _ajouter_duree(timings, "Pipeline de visualisation (modification)", debut_pipeline)
        figures_json = [pio.to_json(figure, validate=True) for figure in figures]
        ancien_journal = etat.get("journal", [])
        journal_complet = ancien_journal + [
            f"Nouvelle génération après remarque : {remarque}",
            *journal,
        ]
        if figures:
            figures_finales = figures_json
            code_final = code
            debut_reponse = time.perf_counter()
            reponse = _reponse_ecrite_graphiques(figures)
            timings = _ajouter_duree(timings, "Rédaction de la réponse", debut_reponse)
            reponse += "\n\nLa nouvelle version attend une nouvelle validation."
            message_validation = (
                "Voici la nouvelle version. Examine-la avant de valider ou de demander "
                "une autre modification."
            )
        else:
            figures_finales = etat.get("figures", [])
            if not figures_finales:
                raise ValueError(
                    "La modification a échoué et aucune ancienne figure n'est disponible."
                )
            code_final = etat.get("code", "")
            reponse = (
                "La modification n'a pas produit de nouveau graphique. "
                "L'ancienne version est conservée ; consulte le journal pour comprendre "
                "l'échec et demander une autre modification."
            )
            message_validation = (
                "La modification n'a pas produit de nouveau graphique. L'ancienne version "
                "reste affichée. Consulte le journal, puis demande une autre modification "
                "ou valide cette version."
            )
        return {
            "figures": figures_finales,
            "code": code_final,
            "journal": journal_complet,
            "timings": timings,
            "dashboard": None,
            "message_validation": message_validation,
            "messages": [AIMessage(content=reponse)],
        }

    def exporter(etat: EtatAssistant) -> dict:
        """Exporte les graphiques après validation humaine explicite."""
        figures = [pio.from_json(figure) for figure in etat.get("figures", [])]
        if not figures:
            raise ValueError("Aucun graphique à exporter.")
        chemin = SRC.parent / "outputs" / f"dashboard-{uuid4().hex}.html"
        debut_export = time.perf_counter()
        dashboard = exporter_dashboard(
            figures,
            str(chemin),
            "Dashboard validé",
        )
        return {
            "dashboard": dashboard,
            "timings": _ajouter_duree(
                etat.get("timings", []),
                "Export HTML",
                debut_export,
            ),
            "messages": [
                AIMessage(content=f"Dashboard validé et exporté : {dashboard}")
            ],
        }

    graphe = StateGraph(EtatAssistant)
    graphe.add_node("resumer_historique", resumer_historique)
    graphe.add_node("routeur", router)
    graphe.add_node("documentation", documentation)
    graphe.add_node("analyse", analyse)
    graphe.add_node("visualisation", visualisation)
    graphe.add_node("validation_humaine", validation_humaine)
    graphe.add_node("regenerer_visualisation", regenerer_visualisation)
    graphe.add_node("exporter_dashboard", exporter)

    graphe.add_edge(START, "resumer_historique")
    graphe.add_edge("resumer_historique", "routeur")
    graphe.add_conditional_edges(
        "routeur",
        lambda etat: etat["destination"],
        {
            "documentation": "documentation",
            "analyse": "analyse",
            "visualisation": "visualisation",
        },
    )
    graphe.add_edge("documentation", END)
    graphe.add_edge("analyse", END)
    graphe.add_conditional_edges(
        "visualisation",
        lambda etat: "validation" if etat.get("figures") else "fin",
        {
            "validation": "validation_humaine",
            "fin": END,
        },
    )
    graphe.add_conditional_edges(
        "validation_humaine",
        lambda etat: etat["action_validation"],
        {
            "valider": "exporter_dashboard",
            "modifier": "regenerer_visualisation",
        },
    )
    graphe.add_conditional_edges(
        "regenerer_visualisation",
        lambda etat: "validation" if etat.get("figures") else "fin",
        {
            "validation": "validation_humaine",
            "fin": END,
        },
    )
    graphe.add_edge("exporter_dashboard", END)

    return graphe.compile(checkpointer=InMemorySaver())
