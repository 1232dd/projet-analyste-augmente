import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import viz_pipeline as viz  # noqa: E402


class VizPipelineTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "category": ["A", "B"] * 15,
            "measure": list(range(30)),
        })
        self.recommendation = viz.Recommandation(
            raisonnement="Comparer la mesure selon la catégorie.",
            graphiques=[
                viz.Graphique(
                    type="bar",
                    x="category",
                    y="measure",
                    titre="Mesure par catégorie",
                    justification="Le graphique compare les groupes.",
                )
            ],
        )

    def test_normalizes_column_names_without_mutating_input(self):
        original = pd.DataFrame({" Call  Failure ": [1], "Age": [20]})

        normalized = viz._normaliser_colonnes(original)

        self.assertEqual(list(normalized.columns), ["Call Failure", "Age"])
        self.assertEqual(list(original.columns), [" Call  Failure ", "Age"])

    def test_only_executes_allowed_plotly_calls(self):
        code = 'figures = [px.bar(df, x="category", y="measure", title="Test")]'

        figures, error = viz.executer_isole(code, self.df)

        self.assertIsNone(error)
        self.assertEqual(len(figures), 1)
        self.assertIsInstance(figures[0], viz.go.Figure)

    def test_rejects_imports_and_arbitrary_statements(self):
        code = 'import os\nfigures = [px.bar(df, x="category", y="measure")]'

        figures, error = viz.executer_isole(code, self.df)

        self.assertIsNone(figures)
        self.assertIn("Code refusé", error)

    def test_generated_code_must_match_recommendation(self):
        code = 'figures = [px.bar(df, x="category", y="measure", title="Autre titre")]'

        error = viz._verifier_code_recommandation(code, self.recommendation)

        self.assertIn("title", error)

    def test_bar_without_measure_is_normalized_to_count_histogram(self):
        counts = viz.Recommandation(
            raisonnement="Compter les lignes par catégorie.",
            graphiques=[
                viz.Graphique(
                    type="bar",
                    x="category",
                    titre="Effectifs par catégorie",
                    justification="Un comptage compare les catégories.",
                )
            ],
        )

        with patch.object(viz, "structurer", return_value=counts):
            recommendation = viz.recommander(object(), "résumé", "compter par catégorie")

        self.assertEqual(recommendation.graphiques[0].type, "histogram")

    def test_percentage_request_normalizes_count_histogram(self):
        recommendation = viz.Recommandation(
            raisonnement="Comparer les effectifs en pourcentage.",
            graphiques=[
                viz.Graphique(
                    type="histogram",
                    x="category",
                    titre="Effectifs par catégorie",
                    justification="Le graphique compare la part de chaque catégorie.",
                )
            ],
        )
        llm = Mock()
        llm.invoke.return_value = SimpleNamespace(content=(
            '```python\nfigures = [px.histogram(df, x="category", '
            'title="Effectifs par catégorie")]\n```'
        ))

        with patch.object(viz, "structurer", return_value=recommendation):
            figures, journal, code = viz.pipeline(
                self.df,
                "Affiche les pourcentages par catégorie.",
                llm=llm,
            )

        self.assertRegex(code, r"histnorm=['\"]percent['\"]")
        self.assertEqual(figures[0].data[0].histnorm, "percent")
        self.assertEqual(figures[0].layout.yaxis.title.text, "Pourcentage (%)")
        self.assertEqual(figures[0].layout.yaxis.ticksuffix, "%")
        self.assertTrue(any("exécution réussie" in entree for entree in journal))
        self.assertTrue(any(entree.startswith("Temps total du pipeline") for entree in journal))
        self.assertTrue(any(entree.startswith("Résumé du dataset") for entree in journal))
        self.assertTrue(any(entree.startswith("Recommandation validée") for entree in journal))
        self.assertTrue(any("génération du code LLM" in entree for entree in journal))
        self.assertTrue(any("validation AST et exécution" in entree for entree in journal))

    def test_churn_rate_by_plan_aggregates_binary_values_as_percent(self):
        df = pd.DataFrame({
            "Tariff Plan": [1, 1, 1, 2, 2, 2],
            "Churn": [0, 0, 1, 0, 1, 1],
        })
        recommendation = viz.Recommandation(
            raisonnement="Montrer les effectifs en pourcentage.",
            graphiques=[
                viz.Graphique(
                    type="histogram",
                    x="Tariff Plan",
                    histnorm="percent",
                    titre="Taux de résiliation par forfait",
                    justification="Comparer les forfaits.",
                )
            ],
        )
        code = (
            '```python\nfigures = [px.bar(df, x="Tariff Plan", y="Churn", '
            'title="Taux de résiliation par forfait")]\n```'
        )
        with (
            patch.object(viz, "recommander", return_value=recommendation),
            patch.object(viz, "generer_code", return_value=code),
        ):
            figures, journal, _ = viz.pipeline(
                df,
                "Compare le taux de résiliation (Churn) selon le forfait "
                "(Tariff Plan), avec l'axe vertical en pourcentage.",
                llm=object(),
            )

        self.assertEqual(len(figures), 1)
        self.assertEqual(list(figures[0].data[0].x), ["1", "2"])
        self.assertAlmostEqual(float(figures[0].data[0].y[0]), 100 / 3)
        self.assertAlmostEqual(float(figures[0].data[0].y[1]), 200 / 3)
        self.assertEqual(figures[0].layout.yaxis.title.text, "Taux de résiliation (%)")
        self.assertEqual(figures[0].layout.yaxis.ticksuffix, "%")
        self.assertEqual(figures[0].layout.yaxis.range, (0, 100))
        self.assertTrue(any("exécution réussie" in entree for entree in journal))

    def test_percentage_request_converts_pie_and_categorical_y(self):
        df = pd.DataFrame({"Autre": ["A", "B"] * 10, "Churn": [0, 1] * 10})
        recommendation = viz.Recommandation(
            raisonnement="Montrer la répartition de Churn.",
            graphiques=[
                viz.Graphique(
                    type="pie",
                    x="Churn",
                    titre="Churn en pourcentage",
                    justification="Montrer les parts.",
                ),
                viz.Graphique(
                    type="pie",
                    x="Autre",
                    y="Churn",
                    histnorm="percent",
                    titre="Répartition de Churn",
                    justification="Montrer les parts.",
                ),
            ],
        )

        adapted = viz._adapter_recommandation_pourcentages(
            df,
            "Répartition des clients selon Churn. Affiche les pourcentages.",
            recommendation,
        )

        self.assertEqual([graphique.type for graphique in adapted.graphiques], ["histogram", "histogram"])
        self.assertEqual([graphique.x for graphique in adapted.graphiques], ["Churn", "Churn"])
        self.assertEqual([graphique.histnorm for graphique in adapted.graphiques], ["percent", "percent"])
        self.assertTrue(all(graphique.y is None for graphique in adapted.graphiques))

    def test_normalizes_french_chart_type_labels(self):
        graphique = viz.Graphique.model_validate({
            "type": "Camembert",
            "x": "category",
            "y": "measure",
            "titre": "Répartition",
            "justification": "Comparer les catégories.",
        })

        self.assertEqual(graphique.type, "pie")

    def test_pipeline_repairs_bad_code_and_succeeds_on_second_attempt(self):
        bad_code = "```python\nimport os\nfigures = []\n```"
        good_code = (
            '```python\nfigures = [px.bar(df, x="category", y="measure", '
            'title="Mesure par catégorie")]\n```'
        )
        with (
            patch.object(viz, "recommander", return_value=self.recommendation),
            patch.object(viz, "generer_code", side_effect=[bad_code, good_code]) as generate,
        ):
            figures, journal, code = viz.pipeline(
                self.df,
                "Compare les mesures.",
                llm=object(),
                max_essais=2,
            )

        self.assertEqual(len(figures), 1)
        self.assertEqual(generate.call_count, 2)
        self.assertIn("Code refusé", generate.call_args_list[1].kwargs["erreur"])
        self.assertTrue(any(entree.startswith("Essai 2 : validation") for entree in journal))
        self.assertIn('px.bar(df, x="category"', code)

    def test_pipeline_revises_invalid_recommendation(self):
        invalid_recommendation = viz.Recommandation(
            raisonnement="Comparer deux colonnes.",
            graphiques=[
                viz.Graphique(
                    type="bar",
                    x="category",
                    y="category",
                    titre="Comparaison invalide",
                    justification="La catégorie ne doit pas servir de mesure.",
                )
            ],
        )
        good_code = (
            '```python\nfigures = [px.bar(df, x="category", y="measure", '
            'title="Mesure par catégorie")]\n```'
        )
        with (
            patch.object(
                viz,
                "recommander",
                side_effect=[invalid_recommendation, self.recommendation],
            ) as recommend,
            patch.object(viz, "generer_code", return_value=good_code),
        ):
            figures, journal, _ = viz.pipeline(
                self.df,
                "Compare les mesures.",
                llm=object(),
                max_essais=2,
            )

        self.assertEqual(len(figures), 1)
        self.assertEqual(recommend.call_count, 2)
        self.assertIn("catégorie codée", recommend.call_args_list[1].kwargs["erreur"])
        self.assertTrue(any(entree.startswith("Recommandation 1 refusée") for entree in journal))

    def test_exports_multiple_figures_to_one_html_file(self):
        figures, error = viz.executer_isole(
            'figures = [px.bar(df, x="category", y="measure"), '
            'px.histogram(df, x="category")]',
            self.df,
        )
        self.assertIsNone(error)

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = viz.exporter_dashboard(
                figures,
                str(Path(temporary_directory) / "dashboard.html"),
                "Test <Dashboard>",
            )
            page = Path(path).read_text(encoding="utf-8")

        self.assertIn("<h1>Test &lt;Dashboard&gt;</h1>", page)
        self.assertEqual(page.count('class="plotly-graph-div"'), 2)


if __name__ == "__main__":
    unittest.main()
