import importlib.util
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from langfuse.types import OtelSpanIdentifier
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver


spec = importlib.util.spec_from_file_location(
    "observabilidad", Path(__file__).with_name("06_observabilidad.py")
)
if spec is None or spec.loader is None:
    raise RuntimeError("No se pudo cargar 06_observabilidad.py para las pruebas.")

observabilidad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observabilidad)


class ModeloSimulado:
    def __init__(self) -> None:
        self.mensajes_recibidos = []
        self.herramientas = []

    def bind_tools(self, herramientas):
        self.herramientas = herramientas
        return self

    def invoke(self, mensajes):
        self.mensajes_recibidos.append(list(mensajes))
        return AIMessage(content="Respuesta simulada.")


class ModeloConHerramienta(ModeloSimulado):
    def __init__(self) -> None:
        super().__init__()
        self.respuestas = iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "fallo_simulado",
                            "args": {"motivo": "prueba"},
                            "id": "fallo-1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="La herramienta falló."),
            ]
        )

    def invoke(self, mensajes):
        self.mensajes_recibidos.append(list(mensajes))
        return next(self.respuestas)


class PruebasObservabilidad(unittest.TestCase):
    def test_correo_ficticio_se_enmascara_en_estructuras_anidadas(self) -> None:
        valor = {
            "input": ["qa+synthetic@example.test"],
            "nested": {"output": "Escribe a qa+synthetic@example.test."},
        }

        resultado = observabilidad.enmascarar_datos(valor)

        self.assertEqual(
            resultado,
            {
                "input": ["[CORREO_OCULTO]"],
                "nested": {"output": "Escribe a [CORREO_OCULTO]."},
            },
        )

    def test_claves_de_entorno_y_formatos_de_token_se_enmascaran(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": "secreto-de-prueba"}):
            resultado = observabilidad.enmascarar_datos(
                "secreto-de-prueba sk-proj-12345678901234567890"
            )

        self.assertEqual(resultado, "[CLAVE_OCULTA] [CLAVE_OCULTA]")

    def test_hook_de_langfuse_enmascara_atributos_antes_de_exportar(self) -> None:
        identificador = OtelSpanIdentifier(trace_id="a" * 32, span_id="b" * 16)
        parametros = SimpleNamespace(
            spans={
                identificador: SimpleNamespace(
                    attributes={
                        "input": "qa+synthetic@example.test",
                        "api_error": "sk-proj-12345678901234567890",
                        "safe": "contenido sintético",
                    }
                )
            }
        )
        mascara = observabilidad._mascara_langfuse()

        resultado = mascara(params=parametros)

        self.assertEqual(
            resultado.span_patches[identificador].set_attributes,
            {
                "input": "[CORREO_OCULTO]",
                "api_error": "[CLAVE_OCULTA]",
            },
        )

    def test_dataset_tiene_diez_ids_unicos_y_ejemplos_de_desarrollo_separados(
        self,
    ) -> None:
        ids = [caso["id"] for caso in observabilidad.CASOS]

        self.assertEqual(len(ids), 10)
        self.assertEqual(len(set(ids)), 10)
        self.assertEqual(len(observabilidad.EJEMPLOS_DESARROLLO), 3)
        self.assertTrue(
            all(
                ("qa+synthetic@example.test" in caso["pregunta"])
                == (caso["id"] == "sintetica-10")
                for caso in observabilidad.CASOS
            )
        )

    def test_tokens_suman_llamadas_y_no_inventan_uso_ausente(self) -> None:
        mensajes = [
            AIMessage(
                content="uno",
                usage_metadata={
                    "input_tokens": 3,
                    "output_tokens": 2,
                    "total_tokens": 5,
                },
            ),
            AIMessage(
                content="dos",
                usage_metadata={
                    "input_tokens": 4,
                    "output_tokens": 1,
                    "total_tokens": 5,
                },
            ),
        ]

        self.assertEqual(
            observabilidad.recopilar_tokens(mensajes),
            {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
        )
        self.assertEqual(
            observabilidad.recopilar_tokens([AIMessage(content="sin uso")]),
            {"input_tokens": None, "output_tokens": None, "total_tokens": None},
        )

    def test_grafo_acepta_prompt_y_herramientas_especificas(self) -> None:
        modulo = observabilidad.cargar_modulo_herramientas()
        modelo = ModeloSimulado()
        herramientas, _ = observabilidad.crear_herramientas_diagnostico(
            modulo, "retraso"
        )

        with SqliteSaver.from_conn_string(":memory:") as checkpointer:
            grafo = modulo.crear_grafo(
                modelo,
                checkpointer,
                instrucciones="Prompt fijado de prueba.",
                herramientas=herramientas,
            )
            grafo.invoke(
                {"messages": [], "llamadas_herramienta_turno": 0},
                config={"configurable": {"thread_id": "prueba-observabilidad"}},
            )

        self.assertEqual(
            modelo.mensajes_recibidos[0][0].content,
            "Prompt fijado de prueba.",
        )
        self.assertIn(
            "retraso_controlado",
            [herramienta.name for herramienta in modelo.herramientas],
        )

    def test_guardar_versiones_es_escritura_local_reutilizable(self) -> None:
        versiones = {
            "langfuse": {"inicial": 1, "mejorado": 2},
            "langsmith": {"inicial": "commit-a", "mejorado": "commit-b"},
        }

        with tempfile.TemporaryDirectory() as directorio:
            destino_original = observabilidad.ARCHIVO_VERSIONES
            try:
                observabilidad.ARCHIVO_VERSIONES = Path(directorio) / "versions.json"
                observabilidad.guardar_versiones(versiones)
                self.assertEqual(
                    observabilidad.json.loads(
                        observabilidad.ARCHIVO_VERSIONES.read_text(encoding="utf-8")
                    ),
                    versiones,
                )
            finally:
                observabilidad.ARCHIVO_VERSIONES = destino_original

    def test_fallo_simulado_aparece_como_error_de_la_herramienta(self) -> None:
        modulo = observabilidad.cargar_modulo_herramientas()
        modelo = ModeloConHerramienta()
        herramientas, _ = observabilidad.crear_herramientas_diagnostico(
            modulo, "fallo"
        )

        with SqliteSaver.from_conn_string(":memory:") as checkpointer:
            grafo = modulo.crear_grafo(
                modelo,
                checkpointer,
                instrucciones="Prompt de diagnóstico.",
                herramientas=herramientas,
            )
            resultado = grafo.invoke(
                {
                    "messages": [HumanMessage(content="Prueba.")],
                    "llamadas_herramienta_turno": 0,
                },
                config={"configurable": {"thread_id": "prueba-fallo"}},
            )

        error = next(
            mensaje
            for mensaje in resultado["messages"]
            if isinstance(mensaje, ToolMessage)
        )
        self.assertEqual(error.status, "error")
        self.assertIn("Fallo de herramienta simulado", error.content)

    def test_retraso_controlado_dura_al_menos_el_tiempo_configurado(self) -> None:
        modulo = observabilidad.cargar_modulo_herramientas()
        herramientas, _ = observabilidad.crear_herramientas_diagnostico(
            modulo, "retraso"
        )
        herramienta = next(
            herramienta
            for herramienta in herramientas
            if herramienta.name == "retraso_controlado"
        )
        inicio = time.perf_counter()

        resultado = herramienta.invoke({"motivo": "prueba"})

        self.assertGreaterEqual(
            time.perf_counter() - inicio,
            observabilidad.SEGUNDOS_RETRASO,
        )
        self.assertIn("Retraso controlado", resultado)

    def test_puntuacion_manual_se_registra_en_ambas_plataformas(self) -> None:
        class ClienteSimulado:
            def __init__(self) -> None:
                self.registro = None

            def create_score(self, **kwargs):
                self.registro = kwargs

            def create_feedback(self, **kwargs):
                self.registro = kwargs

            def flush(self):
                pass

        cliente_langfuse = ClienteSimulado()
        cliente_langsmith = ClienteSimulado()
        execution_id = uuid4()

        errores = observabilidad.registrar_puntuacion(
            langfuse=cliente_langfuse,
            langsmith=cliente_langsmith,
            execution_id=execution_id,
            veredicto=False,
            comentario="Fallo sintético.",
        )

        self.assertEqual(errores, [])
        self.assertEqual(cliente_langfuse.registro["trace_id"], execution_id.hex)
        self.assertEqual(cliente_langfuse.registro["value"], 0)
        self.assertEqual(cliente_langsmith.registro["run_id"], execution_id)
        self.assertIs(cliente_langsmith.registro["score"], False)


if __name__ == "__main__":
    unittest.main()
