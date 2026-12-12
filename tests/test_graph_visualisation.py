import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pandas as pd
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.types import Command
import plotly.graph_objects as go
import plotly.io as pio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import graph  # noqa: E402


def _outil_factice(query: str = "") -> str:
    return query


class GraphVisualisationTests(unittest.IsolatedAsyncioTestCase):
    async def test_visual_route_runs_pipeline_and_stores_results(self):
        names = ("resumer_dataset", "statistiques", "chercher_documentation")
        tools = [
            StructuredTool.from_function(
                _outil_factice,
                name=name,
                description="Outil factice pour le test.",
            )
            for name in names
        ]
        llm = ChatOpenAI(
            base_url="http://localhost:11434/v1",
            api_key="test",
            model="unused-test-model",
        )
        dataset = pd.DataFrame({"Churn": [0, 1]})
        figure = go.Figure(
            data=[go.Bar(x=["1", "2"], y=[16.83, 2.45])]
        )
        figure.update_layout(
            title="Taux de résiliation par forfait",
            xaxis_title="Tariff Plan",
            yaxis_title="Taux de résiliation (%)",
        )
        journal = ["Essai 1 : exécution réussie."]
        code = 'figures = [px.histogram(df, x="Churn")]'

        with (
            patch.object(graph, "get_llm", return_value=llm),
            patch.object(
                graph.CLIENT_MCP,
                "get_tools",
                new=AsyncMock(return_value=tools),
            ),
            patch.object(
                graph,
                "structurer",
                return_value=graph.Route(
                    raisonnement="La demande sollicite un graphique.",
                    destination="visualisation",
                ),
            ),
            patch.object(graph, "charger_dataset", return_value=dataset),
            patch.object(graph, "visualiser", return_value=([figure], journal, code)) as run_pipeline,
            patch.object(
                graph,
                "exporter_dashboard",
                return_value="C:/projet/outputs/dashboard-test.html",
            ) as export_dashboard,
        ):
            compiled = await graph.construire_graphe()
            config = {"configurable": {"thread_id": "visualisation-test"}}
            result = await compiled.ainvoke(
                {"messages": [HumanMessage(content="Montre le churn en graphique.")]},
                config=config,
            )

            self.assertIn("__interrupt__", result)
            self.assertTrue(any("Routage LLM" in timing for timing in result["timings"]))
            self.assertTrue(any("Pipeline de visualisation" in timing for timing in result["timings"]))
            self.assertTrue(any("Rédaction de la réponse" in timing for timing in result["timings"]))
            self.assertIn("16,83 %", result["messages"][-1].content)
            self.assertIn("2,45 %", result["messages"][-1].content)
            payload = result["__interrupt__"][0].value
            self.assertEqual(payload["type"], "validation_visualisation")
            self.assertTrue(any("Chargement CSV" in timing for timing in payload["timings"]))
            self.assertEqual(payload["code"], code)
            self.assertIsInstance(pio.from_json(payload["figures"][0]), go.Figure)
            export_dashboard.assert_not_called()

            revision = await compiled.ainvoke(
                Command(resume={
                    "action": "modifier",
                    "remarque": "Affiche les pourcentages.",
                }),
                config=config,
            )
            self.assertIn("__interrupt__", revision)
            self.assertTrue(any("modification" in timing for timing in revision["timings"]))
            self.assertIn("Affiche les pourcentages", run_pipeline.call_args_list[1].args[1])
            self.assertEqual(run_pipeline.call_count, 2)

            approved = await compiled.ainvoke(
                Command(resume={"action": "valider"}),
                config=config,
            )

        self.assertEqual(run_pipeline.call_args_list[0].args[1], "Montre le churn en graphique.")
        self.assertEqual(approved["dashboard"], "C:/projet/outputs/dashboard-test.html")
        export_dashboard.assert_called_once()
        self.assertIsInstance(export_dashboard.call_args.args[0][0], go.Figure)
        self.assertIn("Dashboard validé et exporté", approved["messages"][-1].content)

    def test_validation_requires_allowed_action_and_remark_for_changes(self):
        self.assertEqual(graph._interpreter_validation({"action": "valider"}), ("valider", ""))
        with self.assertRaisesRegex(ValueError, "remarque non vide"):
            graph._interpreter_validation({"action": "modifier", "remarque": "  "})
        with self.assertRaisesRegex(ValueError, "Action invalide"):
            graph._interpreter_validation({"action": "ignorer"})

    async def test_failed_modification_keeps_previous_chart_and_shows_journal(self):
        names = ("resumer_dataset", "statistiques", "chercher_documentation")
        tools = [
            StructuredTool.from_function(
                _outil_factice,
                name=name,
                description="Outil factice pour le test.",
            )
            for name in names
        ]
        llm = ChatOpenAI(
            base_url="http://localhost:11434/v1",
            api_key="test",
            model="unused-test-model",
        )
        dataset = pd.DataFrame({"Churn": [0, 1]})
        figure = go.Figure()
        code = 'figures = [px.histogram(df, x="Churn")]'
        with (
            patch.object(graph, "get_llm", return_value=llm),
            patch.object(
                graph.CLIENT_MCP,
                "get_tools",
                new=AsyncMock(return_value=tools),
            ),
            patch.object(
                graph,
                "structurer",
                return_value=graph.Route(
                    raisonnement="La demande sollicite un graphique.",
                    destination="visualisation",
                ),
            ),
            patch.object(graph, "charger_dataset", return_value=dataset),
            patch.object(
                graph,
                "visualiser",
                side_effect=[
                    ([figure], ["Première version réussie."], code),
                    ([], ["Échec : aucune recommandation valide."], ""),
                ],
            ),
        ):
            compiled = await graph.construire_graphe()
            config = {"configurable": {"thread_id": "visualisation-echec-test"}}
            premiere_version = await compiled.ainvoke(
                {"messages": [HumanMessage(content="Montre le churn en graphique.")]},
                config=config,
            )
            self.assertIn("__interrupt__", premiere_version)
            resultat = await compiled.ainvoke(
                Command(resume={
                    "action": "modifier",
                    "remarque": "Change le titre.",
                }),
                config=config,
            )

        payload = resultat["__interrupt__"][0].value
        self.assertIn("ancienne version reste affichée", payload["message"])
        self.assertIn("Échec : aucune recommandation valide.", "\n".join(payload["journal"]))
        self.assertEqual(payload["code"], code)
        self.assertEqual(len(payload["figures"]), 1)
        self.assertIn(
            "La modification n'a pas produit de nouveau graphique",
            resultat["messages"][-1].content,
        )


if __name__ == "__main__":
    unittest.main()
