import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool, ToolException
from langgraph.checkpoint.sqlite import SqliteSaver
from openai import OpenAIError


os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
spec = importlib.util.spec_from_file_location(
    "herramientas", Path(__file__).with_name("04_herramientas.py")
)
if spec is None or spec.loader is None:
    raise RuntimeError("No se pudo cargar 04_herramientas.py para las pruebas.")

modulo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(modulo)


def crear_llamada(nombre: str, identificador: str, argumentos: dict[str, object]) -> dict:
    return {
        "name": nombre,
        "args": argumentos,
        "id": identificador,
        "type": "tool_call",
    }


class ModeloSimulado:
    """Devuelve respuestas preparadas sin conectarse a un proveedor real."""

    def __init__(self, respuestas: list[AIMessage | Exception]) -> None:
        self.respuestas = iter(respuestas)
        self.llamadas = 0
        self.herramientas = []
        self.mensajes_recibidos = []

    def bind_tools(self, herramientas):
        self.herramientas = herramientas
        return self

    def invoke(self, mensajes):
        self.llamadas += 1
        self.mensajes_recibidos.append(list(mensajes))
        respuesta = next(self.respuestas)
        if isinstance(respuesta, Exception):
            raise respuesta
        return respuesta


def invocar(modelo: ModeloSimulado, texto: str = "pregunta de prueba"):
    with SqliteSaver.from_conn_string(":memory:") as checkpointer:
        grafo = modulo.crear_grafo(modelo, checkpointer)
        return grafo.invoke(
            {
                "messages": [HumanMessage(content=texto)],
                "llamadas_herramienta_turno": 0,
            },
            config={"configurable": {"thread_id": "prueba"}},
        )


class PruebasRutasHerramientas(unittest.TestCase):
    def test_respuesta_directa_no_llama_herramientas(self) -> None:
        modelo = ModeloSimulado([AIMessage(content="Puedo responder directamente.")])

        resultado = invocar(modelo)

        self.assertEqual(resultado["messages"][-1].content, "Puedo responder directamente.")
        self.assertEqual(resultado["llamadas_herramienta_turno"], 0)
        self.assertEqual(modelo.llamadas, 1)

    def test_consultar_ticket_invoca_la_herramienta_correcta(self) -> None:
        modelo = ModeloSimulado(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        crear_llamada(
                            "consultar_ticket",
                            "ticket-1",
                            {"ticket_id": "TCK-1001"},
                        )
                    ],
                ),
                AIMessage(content="El ticket está abierto."),
            ]
        )

        resultado = invocar(modelo, "¿Qué pasa con TCK-1001?")

        mensajes_herramienta = [
            mensaje for mensaje in resultado["messages"] if isinstance(mensaje, ToolMessage)
        ]
        self.assertEqual(len(mensajes_herramienta), 1)
        self.assertIn("abierto", mensajes_herramienta[0].content)
        self.assertEqual(resultado["messages"][-1].content, "El ticket está abierto.")

    def test_buscar_articulo_invoca_la_herramienta_correcta(self) -> None:
        modelo = ModeloSimulado(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        crear_llamada(
                            "buscar_articulo",
                            "articulo-1",
                            {"article_id": "KB-001"},
                        )
                    ],
                ),
                AIMessage(content="Aquí tienes los pasos para restablecer la contraseña."),
            ]
        )

        resultado = invocar(modelo, "¿Cómo restablezco la contraseña?")

        mensajes_herramienta = [
            mensaje for mensaje in resultado["messages"] if isinstance(mensaje, ToolMessage)
        ]
        self.assertEqual(len(mensajes_herramienta), 1)
        self.assertIn("Restablecer la contraseña", mensajes_herramienta[0].content)
        self.assertIn("pasos", resultado["messages"][-1].content)

    def test_identificadores_invalidos_o_inexistentes_tienen_respuesta_controlada(
        self,
    ) -> None:
        formato_ticket = modulo.consultar_ticket.invoke({"ticket_id": "ticket-mal"})
        ticket_inexistente = modulo.consultar_ticket.invoke({"ticket_id": "TCK-9999"})
        formato_articulo = modulo.buscar_articulo.invoke({"article_id": "articulo-mal"})
        articulo_inexistente = modulo.buscar_articulo.invoke({"article_id": "KB-999"})

        self.assertIn("no válido", formato_ticket)
        self.assertIn("No se encontró", ticket_inexistente)
        self.assertIn("no válido", formato_articulo)
        self.assertIn("No se encontró", articulo_inexistente)

    def test_argumento_de_tipo_incorrecto_vuelve_como_error_de_herramienta(self) -> None:
        modelo = ModeloSimulado(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        crear_llamada(
                            "consultar_ticket",
                            "ticket-mal-tipo",
                            {"ticket_id": ["TCK-1001"]},
                        )
                    ],
                ),
                AIMessage(content="El identificador no tenía el tipo esperado."),
            ]
        )

        resultado = invocar(modelo)

        errores = [
            mensaje
            for mensaje in modelo.mensajes_recibidos[-1]
            if isinstance(mensaje, ToolMessage)
        ]
        self.assertEqual(len(errores), 1)
        self.assertIn("valid string", errores[0].content)
        self.assertEqual(
            resultado["messages"][-1].content,
            "El identificador no tenía el tipo esperado.",
        )

    def test_fallo_de_herramienta_se_devuelve_al_asistente(self) -> None:
        def funcion_fallida(ticket_id: str) -> str:
            raise ToolException(f"fallo temporal simulado para {ticket_id}")

        herramienta_fallida = StructuredTool.from_function(
            func=funcion_fallida,
            name="herramienta_fallida",
            description="Herramienta simulada que falla para probar el manejo de errores.",
            handle_tool_error=True,
        )
        modelo = ModeloSimulado(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        crear_llamada(
                            "herramienta_fallida",
                            "fallo-1",
                            {"ticket_id": "TCK-1001"},
                        )
                    ],
                ),
                AIMessage(content="La consulta falló; inténtalo más tarde."),
            ]
        )

        with patch.object(modulo, "HERRAMIENTAS", [herramienta_fallida]):
            resultado = invocar(modelo)

        error = next(
            mensaje
            for mensaje in modelo.mensajes_recibidos[-1]
            if isinstance(mensaje, ToolMessage)
        )
        self.assertIn("fallo temporal simulado", error.content)
        self.assertEqual(
            resultado["messages"][-1].content,
            "La consulta falló; inténtalo más tarde.",
        )

    def test_fallo_simulado_del_modelo_se_propaga_sin_reintento(self) -> None:
        fallo = OpenAIError("fallo simulado del proveedor")
        modelo = ModeloSimulado([fallo])

        with self.assertRaises(OpenAIError):
            invocar(modelo)

        self.assertEqual(modelo.llamadas, 1)

    def test_no_supera_dos_llamadas_y_el_limite_se_reinicia_en_el_siguiente_turno(
        self,
    ) -> None:
        modelo = ModeloSimulado(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        crear_llamada(
                            "consultar_ticket",
                            "ticket-1",
                            {"ticket_id": "TCK-1001"},
                        ),
                        crear_llamada(
                            "buscar_articulo",
                            "articulo-1",
                            {"article_id": "KB-001"},
                        ),
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        crear_llamada(
                            "consultar_ticket",
                            "ticket-3",
                            {"ticket_id": "TCK-1002"},
                        )
                    ],
                ),
                AIMessage(content="Este es el turno siguiente."),
            ]
        )

        with SqliteSaver.from_conn_string(":memory:") as checkpointer:
            grafo = modulo.crear_grafo(modelo, checkpointer)
            config = {"configurable": {"thread_id": "limite"}}
            primer_turno = grafo.invoke(
                {
                    "messages": [HumanMessage(content="Consulta dos cosas.")],
                    "llamadas_herramienta_turno": 0,
                },
                config=config,
            )
            resultados = {
                mensaje.tool_call_id: mensaje.content
                for mensaje in primer_turno["messages"]
                if isinstance(mensaje, ToolMessage)
            }

            self.assertEqual(primer_turno["llamadas_herramienta_turno"], 2)
            self.assertIn("abierto", resultados["ticket-1"])
            self.assertIn("Restablecer la contraseña", resultados["articulo-1"])
            self.assertIn("no se ejecutó", resultados["ticket-3"])
            self.assertIn("límite", primer_turno["messages"][-1].content)
            self.assertEqual(modelo.llamadas, 2)

            segundo_turno = grafo.invoke(
                {
                    "messages": [HumanMessage(content="Nueva pregunta.")],
                    "llamadas_herramienta_turno": 0,
                },
                config=config,
            )

        self.assertEqual(segundo_turno["llamadas_herramienta_turno"], 0)
        self.assertEqual(segundo_turno["messages"][-1].content, "Este es el turno siguiente.")
        self.assertEqual(modelo.llamadas, 3)

    def test_lote_de_mas_de_dos_llamadas_no_ejecuta_ninguna(self) -> None:
        modelo = ModeloSimulado(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        crear_llamada(
                            "consultar_ticket",
                            "lote-1",
                            {"ticket_id": "TCK-1001"},
                        ),
                        crear_llamada(
                            "buscar_articulo",
                            "lote-2",
                            {"article_id": "KB-001"},
                        ),
                        crear_llamada(
                            "consultar_ticket",
                            "lote-3",
                            {"ticket_id": "TCK-1002"},
                        ),
                    ],
                )
            ]
        )

        resultado = invocar(modelo)

        respuestas = [
            mensaje for mensaje in resultado["messages"] if isinstance(mensaje, ToolMessage)
        ]
        self.assertEqual(len(respuestas), 3)
        self.assertTrue(all("no se ejecutó" in mensaje.content for mensaje in respuestas))
        self.assertEqual(resultado["llamadas_herramienta_turno"], 0)
        self.assertEqual(modelo.llamadas, 1)

    def test_memoria_tras_reinicio_y_conversaciones_separadas(self) -> None:
        class ModeloQueRecuerda:
            def bind_tools(self, herramientas):
                self.herramientas = herramientas
                return self

            def invoke(self, mensajes):
                preguntas = [
                    mensaje.content
                    for mensaje in mensajes
                    if isinstance(mensaje, HumanMessage)
                ]
                if len(preguntas) == 1:
                    return AIMessage(content="He guardado el primer dato.")
                return AIMessage(content=f"El dato anterior era: {preguntas[-2]}")

        with tempfile.TemporaryDirectory() as directorio:
            ruta_bd = str(Path(directorio) / "conversaciones.sqlite")
            config_a = {"configurable": {"thread_id": "conversacion-a"}}
            config_b = {"configurable": {"thread_id": "conversacion-b"}}

            with SqliteSaver.from_conn_string(ruta_bd) as checkpointer:
                grafo = modulo.crear_grafo(ModeloQueRecuerda(), checkpointer)
                grafo.invoke(
                    {
                        "messages": [HumanMessage(content="dato privado A")],
                        "llamadas_herramienta_turno": 0,
                    },
                    config=config_a,
                )
                grafo.invoke(
                    {
                        "messages": [HumanMessage(content="dato privado B")],
                        "llamadas_herramienta_turno": 0,
                    },
                    config=config_b,
                )

            # Cerrar y volver a abrir SQLite simula reiniciar el programa.
            with SqliteSaver.from_conn_string(ruta_bd) as checkpointer:
                grafo = modulo.crear_grafo(ModeloQueRecuerda(), checkpointer)
                respuesta_a = grafo.invoke(
                    {
                        "messages": [HumanMessage(content="¿Qué te dije antes?")],
                        "llamadas_herramienta_turno": 0,
                    },
                    config=config_a,
                )
                respuesta_b = grafo.invoke(
                    {
                        "messages": [HumanMessage(content="¿Qué te dije antes?")],
                        "llamadas_herramienta_turno": 0,
                    },
                    config=config_b,
                )

        self.assertIn("dato privado A", respuesta_a["messages"][-1].content)
        self.assertNotIn("dato privado B", respuesta_a["messages"][-1].content)
        self.assertIn("dato privado B", respuesta_b["messages"][-1].content)
        self.assertNotIn("dato privado A", respuesta_b["messages"][-1].content)


if __name__ == "__main__":
    unittest.main()
