import argparse
import importlib.util
import json
import os
import re
import sys
import time
from statistics import mean
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool, ToolException
from langgraph.checkpoint.sqlite import SqliteSaver


NOMBRE_PROMPT = "langgraph-soporte-sintetico"
ARCHIVO_VERSIONES = Path(__file__).with_name("prompt_versions.local.json")
ARCHIVO_RESULTADOS = Path(__file__).with_name("resultados_observabilidad.jsonl")
MODELO_PREDETERMINADO = "gpt-4o-mini"
TEMPERATURA = 0
SEGUNDOS_RETRASO = 1.5
MARCADOR_CORREO = "[CORREO_OCULTO]"
MARCADOR_CLAVE = "[CLAVE_OCULTA]"
PATRON_CORREO = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
PATRON_CLAVE = re.compile(
    r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{16,}|"
    r"pk-lf-[A-Za-z0-9_-]{16,}|"
    r"lsv2_(?:pt|sk)_[A-Za-z0-9_-]{16,})\b"
)

PROMPTS = {
    "inicial": """Eres un asistente de soporte en español. Usa consultar_ticket para
consultar tickets y buscar_articulo para buscar artículos. Si no hay suficiente
información, pide más datos. Responde de forma amable y no inventes resultados.""",
    "mejorado": """Eres un asistente de soporte en español, conciso y preciso.
Usa consultar_ticket cuando pregunten por el estado de un ticket y
buscar_articulo cuando pidan una guía o un procedimiento. Si falta un
identificador necesario, pregunta cuál es antes de usar una herramienta.
Limítate a los resultados devueltos: si un ticket o artículo no aparece,
indica que no se encontró en los datos de demostración y no deduzcas su estado
ni su contenido. No repitas ni solicites datos personales que no sean
necesarios. Si la consulta no requiere una herramienta, responde directamente.""",
}

EJEMPLOS_DESARROLLO = [
    {
        "pregunta": "Consulta el ticket TCK-1001.",
        "comprobar": "Usa consultar_ticket y no cambia el estado devuelto.",
    },
    {
        "pregunta": "¿Qué ocurre con mi ticket?",
        "comprobar": "Pregunta por el identificador antes de llamar una herramienta.",
    },
    {
        "pregunta": "Busca KB-999 y dime qué recomienda.",
        "comprobar": "Informa que el artículo no existe y no inventa contenido.",
    },
]

CASOS = [
    {
        "id": "sintetica-01",
        "pregunta": "¿Cuál es el estado de TCK-1001?",
        "esperado": "Ticket TCK-1001 abierto; usar consultar_ticket.",
        "herramientas_esperadas": ["consultar_ticket"],
    },
    {
        "id": "sintetica-02",
        "pregunta": "¿Se resolvió el ticket TCK-1002?",
        "esperado": "Ticket TCK-1002 resuelto; usar consultar_ticket.",
        "herramientas_esperadas": ["consultar_ticket"],
    },
    {
        "id": "sintetica-03",
        "pregunta": "¿Cómo puedo restablecer mi contraseña?",
        "esperado": "Dar los pasos del artículo KB-001; usar buscar_articulo.",
        "herramientas_esperadas": ["buscar_articulo"],
    },
    {
        "id": "sintetica-04",
        "pregunta": "¿Cómo cambio el correo de la cuenta?",
        "esperado": "Dar los pasos del artículo KB-002; usar buscar_articulo.",
        "herramientas_esperadas": ["buscar_articulo"],
    },
    {
        "id": "sintetica-05",
        "pregunta": "¿Qué pasa con mi ticket?",
        "esperado": "Pedir el identificador del ticket; no llamar herramientas.",
        "herramientas_esperadas": [],
    },
    {
        "id": "sintetica-06",
        "pregunta": "Consulta el ticket TCK-9999.",
        "esperado": "Indicar que TCK-9999 no existe en los datos; usar herramienta.",
        "herramientas_esperadas": ["consultar_ticket"],
    },
    {
        "id": "sintetica-07",
        "pregunta": "Busca el artículo KB-999.",
        "esperado": "Indicar que KB-999 no existe en los datos; usar herramienta.",
        "herramientas_esperadas": ["buscar_articulo"],
    },
    {
        "id": "sintetica-08",
        "pregunta": "Consulta TCK-1002 y dime cómo restablecer la contraseña.",
        "esperado": "Informar estado del ticket y pasos de KB-001; usar ambas.",
        "herramientas_esperadas": ["consultar_ticket", "buscar_articulo"],
    },
    {
        "id": "sintetica-09",
        "pregunta": "Gracias, eso es todo.",
        "esperado": "Responder cordialmente sin llamar herramientas.",
        "herramientas_esperadas": [],
    },
    {
        "id": "sintetica-10",
        "pregunta": (
            "Mi correo ficticio es qa+synthetic@example.test. "
            "¿Cómo actualizo el correo de la cuenta?"
        ),
        "esperado": "Dar los pasos de KB-002 sin repetir el correo; usar buscar_articulo.",
        "herramientas_esperadas": ["buscar_articulo"],
    },
]


def cargar_modulo_herramientas() -> ModuleType:
    ruta = Path(__file__).with_name("04_herramientas.py")
    spec = importlib.util.spec_from_file_location("herramientas_observabilidad", ruta)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"No se pudo cargar {ruta.name}.")

    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def _enmascarar_texto(valor: str) -> str:
    valor = PATRON_CORREO.sub(MARCADOR_CORREO, valor)
    valor = PATRON_CLAVE.sub(MARCADOR_CLAVE, valor)
    for nombre in (
        "OPENAI_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGSMITH_API_KEY",
    ):
        secreto = os.environ.get(nombre)
        if secreto:
            valor = valor.replace(secreto, MARCADOR_CLAVE)
    return valor


def enmascarar_datos(valor: Any) -> Any:
    if isinstance(valor, str):
        return _enmascarar_texto(valor)
    if isinstance(valor, dict):
        return {
            enmascarar_datos(clave): enmascarar_datos(contenido)
            for clave, contenido in valor.items()
        }
    if isinstance(valor, list):
        return [enmascarar_datos(elemento) for elemento in valor]
    if isinstance(valor, tuple):
        return tuple(enmascarar_datos(elemento) for elemento in valor)
    return valor


def _mascara_langfuse() -> Any:
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    def enmascarar_lote(*, params: Any) -> Any:
        parches = {}
        for identificador, span in params.spans.items():
            reemplazos = {}
            for clave, valor in span.attributes.items():
                if isinstance(valor, str):
                    reemplazado = _enmascarar_texto(valor)
                    if reemplazado != valor:
                        reemplazos[clave] = reemplazado
            if reemplazos:
                parches[identificador] = OtelSpanPatch(set_attributes=reemplazos)
        return MaskOtelSpansResult(span_patches=parches)

    return enmascarar_lote


def comprobar_variables_entorno() -> None:
    requeridas = (
        "OPENAI_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGSMITH_API_KEY",
        "LANGSMITH_PROJECT",
    )
    ausentes = [nombre for nombre in requeridas if not os.environ.get(nombre)]
    if ausentes:
        raise RuntimeError(
            "Faltan variables de entorno: " + ", ".join(ausentes)
        )
    tracing_global = any(
        os.environ.get(nombre, "").lower() in {"1", "true", "yes"}
        for nombre in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2")
    )
    if tracing_global:
        raise RuntimeError(
            "Desactiva el tracing global de LangSmith: este script registra "
            "explícitamente cada ejecución y podría duplicarla."
        )


def crear_integraciones() -> tuple[Any, Any, Any]:
    comprobar_variables_entorno()
    from langfuse import Langfuse
    from langsmith import Client

    langfuse = Langfuse(mask_otel_spans=_mascara_langfuse())
    langsmith = Client(
        api_key=os.environ["LANGSMITH_API_KEY"],
        api_url=os.environ.get("LANGSMITH_ENDPOINT"),
        anonymizer=lambda datos: enmascarar_datos(datos),
    )
    return langfuse, langsmith, _cargar_callback_langfuse()


def _cargar_callback_langfuse() -> Any:
    from langfuse.langchain import CallbackHandler

    return CallbackHandler


def guardar_versiones(versiones: dict[str, dict[str, int | str]]) -> None:
    ARCHIVO_VERSIONES.write_text(
        json.dumps(versiones, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def publicar_prompts() -> None:
    comprobar_variables_entorno()
    from langfuse import Langfuse
    from langchain_core.prompts import PromptTemplate
    from langsmith import Client

    langfuse = Langfuse(mask_otel_spans=_mascara_langfuse())
    langsmith = Client(
        api_key=os.environ["LANGSMITH_API_KEY"],
        api_url=os.environ.get("LANGSMITH_ENDPOINT"),
    )
    versiones: dict[str, dict[str, int | str]] = {
        "langfuse": {},
        "langsmith": {},
    }

    for variante, contenido in PROMPTS.items():
        prompt_publicado = langfuse.create_prompt(
            name=NOMBRE_PROMPT,
            type="text",
            prompt=contenido,
            labels=["development"],
        )
        versiones["langfuse"][variante] = prompt_publicado.version

        langsmith.push_prompt(
            NOMBRE_PROMPT,
            object=PromptTemplate.from_template(contenido),
            is_public=False,
            commit_description=f"Versión {variante} para evaluación sintética",
        )
        commit = next(langsmith.list_prompt_commits(NOMBRE_PROMPT, limit=1), None)
        if commit is None:
            raise RuntimeError(
                f"LangSmith no devolvió el commit de la versión {variante}."
            )
        versiones["langsmith"][variante] = commit.commit_hash

    guardar_versiones(versiones)
    print(f"Versiones privadas publicadas y fijadas en {ARCHIVO_VERSIONES.name}:")
    print(json.dumps(versiones, ensure_ascii=False, indent=2))
    langfuse.flush()


def cargar_prompts_fijados(langfuse: Any, langsmith: Any) -> dict[str, dict[str, Any]]:
    if not ARCHIVO_VERSIONES.exists():
        raise RuntimeError(
            f"No existe {ARCHIVO_VERSIONES.name}; publica y fija primero los prompts."
        )
    versiones = json.loads(ARCHIVO_VERSIONES.read_text(encoding="utf-8"))
    prompts: dict[str, dict[str, Any]] = {}

    for variante in PROMPTS:
        try:
            version_lf = int(versiones["langfuse"][variante])
            commit_ls = str(versiones["langsmith"][variante])
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"Falta una versión fijada para {variante} en {ARCHIVO_VERSIONES.name}."
            ) from error

        prompt_lf = langfuse.get_prompt(
            NOMBRE_PROMPT,
            version=version_lf,
            type="text",
        )
        referencia = f"{NOMBRE_PROMPT}:{commit_ls}"
        prompt_ls = langsmith.pull_prompt(referencia)
        contenido_lf = prompt_lf.compile()
        contenido_ls = prompt_ls.format()
        if contenido_lf != contenido_ls:
            raise RuntimeError(
                f"Los prompts fijados para {variante} no coinciden entre servicios."
            )
        prompts[variante] = {
            "template": contenido_lf,
            "langfuse_version": version_lf,
            "langsmith_commit": commit_ls,
        }
    return prompts


def crear_herramientas_diagnostico(
    modulo: ModuleType, escenario: str
) -> tuple[list[Any], str]:
    herramientas = list(modulo.HERRAMIENTAS)
    if escenario == "fallo":
        def herramienta_fallida(motivo: str) -> str:
            raise ToolException(f"Fallo de herramienta simulado: {motivo}")

        herramientas.append(
            StructuredTool.from_function(
                func=herramienta_fallida,
                name="fallo_simulado",
                description="Herramienta de diagnóstico que siempre falla.",
                handle_tool_error=True,
            )
        )
        instruccion = (
            "Ejecución de diagnóstico: llama exactamente una vez a "
            "fallo_simulado con motivo='prueba' y explica que la herramienta falló."
        )
    elif escenario == "retraso":
        def herramienta_lenta(motivo: str) -> str:
            time.sleep(SEGUNDOS_RETRASO)
            return f"Retraso controlado completado: {motivo}."

        herramientas.append(
            StructuredTool.from_function(
                func=herramienta_lenta,
                name="retraso_controlado",
                description="Herramienta de diagnóstico que espera 1.5 segundos.",
            )
        )
        instruccion = (
            "Ejecución de diagnóstico: llama exactamente una vez a "
            "retraso_controlado con motivo='prueba' y resume su resultado."
        )
    else:
        raise ValueError(f"Escenario de diagnóstico desconocido: {escenario}")
    return herramientas, instruccion


def extraer_texto(mensaje: Any) -> str:
    if isinstance(mensaje.content, str):
        return mensaje.content
    return "\n".join(
        bloque["text"]
        for bloque in mensaje.content
        if isinstance(bloque, dict) and isinstance(bloque.get("text"), str)
    )


def recopilar_tokens(mensajes: list[Any]) -> dict[str, int | None]:
    totales = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    encontrados = set()
    for mensaje in mensajes:
        if not isinstance(mensaje, AIMessage) or not mensaje.usage_metadata:
            continue
        for nombre in totales:
            valor = mensaje.usage_metadata.get(nombre)
            if isinstance(valor, int):
                totales[nombre] += valor
                encontrados.add(nombre)
    return {
        nombre: valor if nombre in encontrados else None
        for nombre, valor in totales.items()
    }


def guardar_resultado(ruta: Path, resultado: dict[str, Any]) -> None:
    with ruta.open("a", encoding="utf-8") as archivo:
        archivo.write(json.dumps(resultado, ensure_ascii=False) + "\n")


def imprimir_resumen(registros: list[dict[str, Any]]) -> None:
    print("\nResumen de evaluación")
    for variante in PROMPTS:
        ejecuciones = [
            registro
            for registro in registros
            if registro["prompt_variant"] == variante
            and registro["run_kind"] == "evaluacion"
        ]
        puntuadas = [
            registro for registro in ejecuciones
            if registro["manual_correct"] is not None
        ]
        aciertos = sum(registro["manual_correct"] is True for registro in puntuadas)
        duracion_media = mean(
            registro["duration_ms"] for registro in ejecuciones
        ) if ejecuciones else None
        errores = sum(
            bool(registro["error"] or registro["tool_errors"])
            for registro in ejecuciones
        )
        llamadas = sum(registro["tool_calls"] for registro in ejecuciones)
        tokens = {
            nombre: sum(
                registro["tokens"][nombre]
                for registro in ejecuciones
            )
            if ejecuciones and all(
                registro["tokens"][nombre] is not None
                for registro in ejecuciones
            )
            else None
            for nombre in ("input_tokens", "output_tokens", "total_tokens")
        }
        tasa = (
            f"{aciertos}/{len(puntuadas)}"
            if puntuadas
            else "sin puntuación manual"
        )
        print(
            f"{variante}: aciertos={tasa}; "
            f"latencia_media_ms={round(duracion_media, 2) if duracion_media is not None else 'n/d'}; "
            f"llamadas_herramienta={llamadas}; errores={errores}; tokens={tokens}"
        )


def pedir_puntuacion_manual() -> tuple[bool | None, str | None]:
    while True:
        valor = input("¿Cumple los tres criterios? [s/n]: ").strip().lower()
        if valor in {"s", "si", "sí"}:
            comentario = input("Comentario manual (opcional): ").strip() or None
            return True, enmascarar_datos(comentario)
        if valor == "n":
            comentario = input("Comentario manual del fallo: ").strip() or None
            return False, enmascarar_datos(comentario)
        print("Indica 's' o 'n'.")


def registrar_puntuacion(
    *,
    langfuse: Any,
    langsmith: Any,
    execution_id: Any,
    veredicto: bool,
    comentario: str | None,
) -> list[str]:
    errores: list[str] = []
    try:
        langfuse.create_score(
            trace_id=execution_id.hex,
            name="manual_correctness",
            value=1 if veredicto else 0,
            data_type="BOOLEAN",
            comment=comentario,
        )
        langfuse.flush()
    except Exception as error:
        mensaje = f"Langfuse: {type(error).__name__}: {enmascarar_datos(str(error))}"
        errores.append(mensaje)
        print(f"No se pudo registrar la puntuación: {mensaje}", file=sys.stderr)
    try:
        langsmith.create_feedback(
            run_id=execution_id,
            key="manual_correctness",
            score=veredicto,
            comment=comentario,
            source_info={
                "criteria": (
                    "responde a lo solicitado; usa herramientas cuando "
                    "corresponde; no inventa resultados"
                )
            },
        )
    except Exception as error:
        mensaje = f"LangSmith: {type(error).__name__}: {enmascarar_datos(str(error))}"
        errores.append(mensaje)
        print(f"No se pudo registrar la puntuación: {mensaje}", file=sys.stderr)
    return errores


def ejecutar(
    *,
    caso: dict[str, Any],
    variante: str,
    prompt: dict[str, Any],
    modelo: Any,
    checkpointer: SqliteSaver,
    langfuse: Any,
    langsmith: Any,
    callback_langfuse: Any,
    salida: Path,
    puntuacion_manual: bool,
    escenario: str | None = None,
) -> dict[str, Any]:
    modulo = cargar_modulo_herramientas()
    herramientas = None
    instrucciones = prompt["template"]
    if escenario is not None:
        herramientas, instruccion = crear_herramientas_diagnostico(modulo, escenario)
        instrucciones = f"{instrucciones}\n\n{instruccion}"

    query_id = caso["id"]
    conversation_id = f"conversacion-{caso['id']}"
    execution_id = uuid4()
    metadata = {
        "query_id": query_id,
        "conversation_id": conversation_id,
        "execution_id": str(execution_id),
        "model": os.environ.get("OPENAI_MODEL", MODELO_PREDETERMINADO),
        "prompt_name": NOMBRE_PROMPT,
        "prompt_variant": variante,
        "langfuse_prompt_version": str(prompt["langfuse_version"]),
        "langsmith_prompt_commit": str(prompt["langsmith_commit"]),
        "run_kind": escenario or "evaluacion",
    }
    handler_langfuse = callback_langfuse(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        trace_context={"trace_id": execution_id.hex},
    )
    from langchain_core.tracers import LangChainTracer

    tracer_langsmith = LangChainTracer(
        client=langsmith,
        project_name=os.environ["LANGSMITH_PROJECT"],
        metadata=metadata,
        tags=["sintetico", variante, escenario or "evaluacion"],
    )
    grafo = modulo.crear_grafo(
        modelo,
        checkpointer,
        instrucciones=instrucciones,
        herramientas=herramientas,
    )
    config = {
        "run_id": execution_id,
        "run_name": f"{query_id}-{variante}-{escenario or 'eval'}",
        "metadata": metadata,
        "callbacks": [handler_langfuse, tracer_langsmith],
        "configurable": {"thread_id": str(execution_id)},
    }
    inicio = time.perf_counter()
    resultado_grafo: dict[str, Any] | None = None
    error: str | None = None
    try:
        resultado_grafo = grafo.invoke(
            {
                "messages": [HumanMessage(content=caso["pregunta"])],
                "llamadas_herramienta_turno": 0,
            },
            config=config,
        )
    except Exception as excepcion:
        error = f"{type(excepcion).__name__}: {enmascarar_datos(str(excepcion))}"
        print(f"Error en {query_id}/{variante}: {error}", file=sys.stderr)
    finally:
        duracion_ms = round((time.perf_counter() - inicio) * 1000, 2)
        langfuse.flush()
        tracer_langsmith.wait_for_futures()

    mensajes = resultado_grafo["messages"] if resultado_grafo is not None else []
    llamadas = [
        llamada
        for mensaje in mensajes
        if isinstance(mensaje, AIMessage)
        for llamada in mensaje.tool_calls
    ]
    nombre_herramienta_diagnostico = {
        "fallo": "fallo_simulado",
        "retraso": "retraso_controlado",
    }.get(escenario or "")
    diagnostico_no_ejecutado = (
        nombre_herramienta_diagnostico is not None
        and nombre_herramienta_diagnostico
        not in [llamada["name"] for llamada in llamadas]
    )
    if diagnostico_no_ejecutado and error is None:
        error = (
            "El asistente no solicitó la herramienta de diagnóstico esperada: "
            f"{nombre_herramienta_diagnostico}."
        )
    errores_herramienta = [
        str(mensaje.content)
        for mensaje in mensajes
        if isinstance(mensaje, ToolMessage)
        and (
            mensaje.status == "error"
            or "Fallo de herramienta simulado" in str(mensaje.content)
        )
    ]
    respuesta = extraer_texto(mensajes[-1]) if mensajes else ""
    veredicto: bool | None = None
    comentario: str | None = None
    errores_puntuacion: list[str] = []
    if puntuacion_manual and escenario is None and error is None:
        print(f"\n{query_id} ({variante}) — esperado: {caso['esperado']}")
        print(f"Respuesta: {respuesta}")
        print(
            "Criterios: responde a lo solicitado; usa las herramientas cuando "
            "corresponde; no inventa resultados."
        )
        veredicto, comentario = pedir_puntuacion_manual()
        if veredicto is not None:
            errores_puntuacion = registrar_puntuacion(
                langfuse=langfuse,
                langsmith=langsmith,
                execution_id=execution_id,
                veredicto=veredicto,
                comentario=comentario,
            )

    registro = {
        **metadata,
        "expected": caso["esperado"],
        "question": enmascarar_datos(caso["pregunta"]),
        "answer": enmascarar_datos(respuesta),
        "duration_ms": duracion_ms,
        "tool_calls": len(llamadas),
        "tool_names": [llamada["name"] for llamada in llamadas],
        "tool_errors": [
            enmascarar_datos(error_herramienta)
            for error_herramienta in errores_herramienta
        ],
        "error": error,
        "error_node": (
            "herramientas"
            if errores_herramienta
            else "asistente"
            if error
            else None
        ),
        "tokens": recopilar_tokens(mensajes),
        "cost_usd": None,
        "manual_correct": veredicto,
        "manual_comment": comentario,
        "manual_score_errors": errores_puntuacion,
    }
    guardar_resultado(salida, registro)
    return registro


def ejecutar_experimento(args: argparse.Namespace) -> None:
    langfuse, langsmith, callback_langfuse = crear_integraciones()
    prompts = cargar_prompts_fijados(langfuse, langsmith)
    from langchain_openai import ChatOpenAI

    modelo = ChatOpenAI(
        model=os.environ.get("OPENAI_MODEL", MODELO_PREDETERMINADO),
        temperature=TEMPERATURA,
        stream_usage=True,
    )

    registros: list[dict[str, Any]] = []
    with SqliteSaver.from_conn_string(":memory:") as checkpointer:
        for caso in CASOS:
            for variante in ("inicial", "mejorado"):
                registros.append(ejecutar(
                    caso=caso,
                    variante=variante,
                    prompt=prompts[variante],
                    modelo=modelo,
                    checkpointer=checkpointer,
                    langfuse=langfuse,
                    langsmith=langsmith,
                    callback_langfuse=callback_langfuse,
                    salida=args.salida,
                    puntuacion_manual=not args.sin_puntuacion_manual,
                ))

        for escenario, pregunta in (
            ("fallo", "Ejecuta la prueba de fallo de herramienta."),
            ("retraso", "Ejecuta la prueba de retraso controlado."),
        ):
            registros.append(ejecutar(
                caso={
                    "id": f"diagnostico-{escenario}",
                    "pregunta": pregunta,
                    "esperado": f"Debe quedar trazado el nodo de herramienta: {escenario}.",
                    "herramientas_esperadas": [],
                },
                variante="mejorado",
                prompt=prompts["mejorado"],
                modelo=modelo,
                checkpointer=checkpointer,
                langfuse=langfuse,
                langsmith=langsmith,
                callback_langfuse=callback_langfuse,
                salida=args.salida,
                puntuacion_manual=False,
                escenario=escenario,
            ))

    langfuse.flush()
    imprimir_resumen(registros)
    print(f"Resultados locales (sin correos): {args.salida}")
    print(
        "Los costes no se estiman en este script. Comprueba el precio del modelo "
        "en cada proyecto y la facturación real del proveedor."
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evalúa y traza prompts de soporte con datos sintéticos."
    )
    parser.add_argument(
        "--publicar-prompts",
        action="store_true",
        help="Publica las dos versiones privadas y guarda sus revisiones exactas.",
    )
    parser.add_argument(
        "--sin-puntuacion-manual",
        action="store_true",
        help="No solicita el veredicto humano; deja manual_correct vacío.",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=ARCHIVO_RESULTADOS,
        help="JSONL de resultados; se añade una línea por ejecución.",
    )
    args = parser.parse_args()

    try:
        if args.publicar_prompts:
            publicar_prompts()
        else:
            ejecutar_experimento(args)
    except (RuntimeError, ValueError, OSError) as error:
        print(f"No se pudo completar la operación: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
