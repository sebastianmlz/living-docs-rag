"""¿La respuesta dice que la documentación no lo tiene? La misma regla para /ask y para los evals."""

from typing import Literal

from ldr.generate.prompts import NO_ANSWER
from ldr.text import normalize

Verdict = Literal["abstained", "mixed", "answered"]

_QUOTES = "\"'“”«»"


def classify(text: str) -> Verdict:
    """¿El LLM se abstuvo?

    - abstained: respondió solo NO_ANSWER. Se toleran comillas, énfasis de Markdown
      (`*`, `_`, `` ` ``) y espacios alrededor, porque el prompt se la muestra entre comillas y el
      modelo a veces las copia o la resalta. Es la misma tolerancia del frontend (`isNoAnswer` en
      living-docs-rag-web): los evals, /ask y la web cuentan como abstención lo mismo.
    - mixed: respondió algo Y además dijo NO_ANSWER (por ejemplo, contesta a medias y dice que no
      encontró el resto). Se reporta aparte para revisarla a mano.
    - answered: no aparece NO_ANSWER. OJO: si el modelo tradujo la frase al inglés para una pregunta
      en inglés, cae aquí. Por eso el reporte lista las respuestas a las preguntas sin respuesta.
    """
    # `normalize` ya quita `*` y `` ` ``, pero no `_` (en código significa algo). Aquí se compara
    # una frase en prosa, así que `_cursiva_` también se quita.
    answer = normalize(text).replace("_", "").strip(_QUOTES + " .")
    target = normalize(NO_ANSWER).replace("_", "").strip(" .")
    if answer == target:
        return "abstained"
    return "mixed" if target in answer else "answered"
