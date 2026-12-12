import unittest
from pathlib import Path

import plotly.express as px
import plotly.io as pio
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src" / "app.py"


class StreamlitAppTests(unittest.TestCase):
    def test_renders_chat_and_visualization_validation(self):
        app = AppTest.from_file(str(APP)).run(timeout=30)

        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Analyste de données augmenté")
        self.assertEqual(len(app.chat_input), 1)

        app.session_state["validation"] = {
            "type": "validation_visualisation",
            "message": "Vérifie le graphique avant l'export.",
            "figures": [pio.to_json(px.histogram(x=[0, 1, 1]))],
            "code": 'figures = [px.histogram(df, x="Churn")]',
            "journal": ["Essai 1 : exécution réussie."],
        }
        app.session_state["validation_index"] = 1
        app.session_state["timings"] = ["Routage LLM : 0.001 s"]
        app.run(timeout=30)

        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("plotly_chart")), 1)
        self.assertIn(
            "Valider et exporter le dashboard",
            [button.label for button in app.button],
        )
        self.assertIn(
            "Régénérer les graphiques",
            [button.label for button in app.button],
        )
        self.assertIn("Routage LLM : 0.001 s", [element.value for element in app.text])

        app.session_state["validation"] = None
        app.session_state["figures"] = []
        app.session_state["journal"] = ["Erreur : aucune recommandation valide."]
        app.run(timeout=30)
        self.assertIn(
            "La génération n'a pas produit de graphique.",
            [warning.value for warning in app.warning],
        )


if __name__ == "__main__":
    unittest.main()
