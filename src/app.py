"""Interface Streamlit pour l'assistant d'analyse de données."""

import asyncio
import sys
import uuid
from pathlib import Path

import plotly.io as pio
import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.types import Command

SRC = Path(__file__).resolve().parent
RACINE = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from graph import construire_graphe  # noqa: E402


@st.cache_resource(show_spinner="Connexion au serveur MCP...")
def obtenir_graphe():
    """Construit le graphe une seule fois pour les reruns Streamlit."""
    return asyncio.run(construire_graphe())


def _texte_message(message: object) -> str:
    """Convertit le contenu d'un message LangChain en texte."""
    contenu = getattr(message, "content", "")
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


def _configuration_graphe() -> dict:
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def _executer_graphe(message: str | None = None, reprise: dict | None = None) -> dict:
    """Lance une nouvelle requête ou reprend le graphe interrompu."""
    graphe = obtenir_graphe()
    configuration = _configuration_graphe()
    if reprise is None:
        if message is None or not message.strip():
            raise ValueError("Le message utilisateur ne peut pas être vide.")
        with st.status("Analyse de la demande...", expanded=True) as statut:
            resultat = asyncio.run(
                graphe.ainvoke(
                    {"messages": [HumanMessage(content=message)]},
                    config=configuration,
                )
            )
            statut.update(label="Analyse terminée", state="complete", expanded=False)
        return resultat

    with st.status("Mise à jour des graphiques...", expanded=True) as statut:
        resultat = asyncio.run(
            graphe.ainvoke(
                Command(resume=reprise),
                config=configuration,
            )
        )
        statut.update(label="Mise à jour terminée", state="complete", expanded=False)
    return resultat


def _appliquer_resultat(resultat: dict) -> None:
    """Met à jour l'historique, les graphiques et l'état de validation."""
    messages = resultat.get("messages", [])
    if messages:
        dernier = messages[-1]
        if getattr(dernier, "type", None) == "ai":
            texte = _texte_message(dernier).strip()
            if texte:
                st.session_state.conversation.append({
                    "role": "assistant",
                    "content": texte,
                })

    interruptions = resultat.get("__interrupt__", ())
    if interruptions:
        payload = interruptions[0].value
        if (
            not isinstance(payload, dict)
            or payload.get("type") != "validation_visualisation"
        ):
            raise ValueError("Le graphe a renvoyé une interruption inattendue.")
        st.session_state.validation = payload
        st.session_state.validation_index += 1
    else:
        st.session_state.validation = None

    st.session_state.timings = resultat.get("timings", [])
    if resultat.get("destination") == "visualisation":
        st.session_state.figures = resultat.get("figures", [])
        st.session_state.journal = resultat.get("journal", [])
        st.session_state.dashboard = resultat.get("dashboard")
    elif resultat.get("dashboard"):
        st.session_state.dashboard = resultat["dashboard"]


def _afficher_graphiques(figures: list[str], prefixe: str) -> None:
    for index, figure_json in enumerate(figures):
        figure = pio.from_json(figure_json)
        st.plotly_chart(
            figure,
            width="stretch",
            key=f"{prefixe}-{index}",
        )


def _afficher_validation(payload: dict) -> None:
    """Présente l'aperçu et les deux actions de validation."""
    st.subheader("Validation du graphique")
    st.info(payload.get("message", "Examine les graphiques avant de continuer."))
    _afficher_graphiques(
        payload.get("figures", []),
        f"validation-{st.session_state.validation_index}",
    )

    with st.expander("Voir le code Plotly généré"):
        st.code(payload.get("code", ""), language="python")
    with st.expander("Voir le journal de génération"):
        st.text("\n".join(payload.get("journal", [])))

    index = st.session_state.validation_index
    if st.button(
        "Valider et exporter le dashboard",
        type="primary",
        key=f"valider-{index}",
    ):
        resultat = _executer_graphe(reprise={"action": "valider"})
        _appliquer_resultat(resultat)
        st.rerun()

    with st.form(key=f"modifier-form-{index}"):
        remarque = st.text_area(
            "Que faut-il modifier ?",
            key=f"remarque-{index}",
        )
        demander_modification = st.form_submit_button("Régénérer les graphiques")

    if demander_modification:
        if not remarque.strip():
            st.warning("Écris une remarque avant de demander une modification.")
        else:
            resultat = _executer_graphe(
                reprise={
                    "action": "modifier",
                    "remarque": remarque.strip(),
                }
            )
            _appliquer_resultat(resultat)
            st.rerun()


def _afficher_telechargement(chemin: str) -> None:
    """Affiche le téléchargement du dashboard exporté par le graphe."""
    dossier_sortie = (RACINE / "outputs").resolve()
    fichier = Path(chemin).resolve()
    if fichier.parent != dossier_sortie:
        raise ValueError("Le dashboard exporté se trouve en dehors du dossier outputs.")
    if not fichier.is_file():
        raise FileNotFoundError(f"Dashboard exporté introuvable : {fichier}")
    st.download_button(
        "Télécharger le dashboard HTML",
        data=fichier.read_bytes(),
        file_name=fichier.name,
        mime="text/html",
        key=f"telecharger-{fichier.name}",
    )


st.set_page_config(page_title="Analyste de données augmenté", layout="wide")
st.title("Analyste de données augmenté")
st.caption("Pose une question sur les données, la documentation ou demande un graphique.")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "conversation" not in st.session_state:
    st.session_state.conversation = []
if "validation" not in st.session_state:
    st.session_state.validation = None
if "validation_index" not in st.session_state:
    st.session_state.validation_index = 0
if "figures" not in st.session_state:
    st.session_state.figures = []
if "journal" not in st.session_state:
    st.session_state.journal = []
if "timings" not in st.session_state:
    st.session_state.timings = []
if "dashboard" not in st.session_state:
    st.session_state.dashboard = None

with st.sidebar:
    st.subheader("Conversation")
    if st.button("Nouvelle conversation", key="nouvelle-conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.conversation = []
        st.session_state.validation = None
        st.session_state.validation_index = 0
        st.session_state.figures = []
        st.session_state.journal = []
        st.session_state.timings = []
        st.session_state.dashboard = None
        st.rerun()

for message in st.session_state.conversation:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if st.session_state.validation is not None:
    _afficher_validation(st.session_state.validation)
elif st.session_state.figures:
    st.subheader("Graphiques approuvés")
    _afficher_graphiques(st.session_state.figures, "graphique-approuve")
    if st.session_state.dashboard:
        _afficher_telechargement(st.session_state.dashboard)
elif st.session_state.journal:
    st.warning("La génération n'a pas produit de graphique.")
    with st.expander("Voir le journal des erreurs", expanded=True):
        st.text("\n".join(st.session_state.journal))

if st.session_state.timings:
    with st.expander("Durée des étapes"):
        st.text("\n".join(st.session_state.timings))

if st.session_state.validation is None:
    demande = st.chat_input("Écris ta question ou ta demande de graphique...")
    if demande and demande.strip():
        st.session_state.conversation.append({
            "role": "user",
            "content": demande.strip(),
        })
        with st.chat_message("user"):
            st.markdown(demande.strip())
        resultat = _executer_graphe(message=demande.strip())
        _appliquer_resultat(resultat)
        st.rerun()
