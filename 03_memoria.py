import argparse
import os
import sys
from uuid import uuid4
from typing import Annotated, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from openai import OpenAIError


ARCHIVO_BD = "conversaciones.sqlite"

INSTRUCCIONES_SOPORTE = """Eres un asistente de soporte amable y conciso. Responde en español.
Ayuda con preguntas generales sobre cuentas, acceso, facturación y pedidos.
No solicites contraseñas, códigos de verificación ni datos completos de pago.
No inventes información privada ni estados de pedidos.
Si preguntan por el estado de un pedido y proporcionan su identificador,
consulta la herramienta disponible. Si no indican el identificador, pídelo.
La herramienta consulta datos de demostración, no un sistema real."""

PEDIDOS_DEMO = {
    "TP-1001": "En preparación. La entrega estimada es el 30 de diciembre.",
    "TP-1002": "Enviado. El paquete está en tránsito.",
}


class Estado(TypedDict):
    # add_messages suma los mensajes nuevos al historial que ya guardó LangGraph.
    messages: Annotated[list[AnyMessage], add_messages]


class ActualizacionEstado(TypedDict, total=False):
    messages: list[AnyMessage]


@tool
def consultar_estado_pedido(numero_pedido: str) -> str:
    """Consulta el estado de un pedido de demostración por su identificador."""
    numero = numero_pedido.strip().upper()
    estado = PEDIDOS_DEMO.get(numero)
    if estado is None:
        return (
            f"No se encontró el pedido {numero_pedido}. "
            "Comprueba el identificador e inténtalo de nuevo."
        )
    return f"Pedido {numero}: {estado}"


HERRAMIENTAS = [consultar_estado_pedido]


def crear_grafo(modelo: BaseChatModel, checkpointer: SqliteSaver):
    # El modelo puede responder con texto o pedir una de estas herramientas.
    modelo_con_herramientas = modelo.bind_tools(HERRAMIENTAS)

    def responder(estado: Estado) -> ActualizacionEstado:
        respuesta = modelo_con_herramientas.invoke(
            [
                SystemMessage(content=INSTRUCCIONES_SOPORTE),
                *estado["messages"],
            ]
        )
        return {"messages": [respuesta]}

    builder = StateGraph(Estado)
    builder.add_node("asistente", responder)
    builder.add_node("herramientas", ToolNode(HERRAMIENTAS))
    builder.add_edge(START, "asistente")
    builder.add_conditional_edges(
        "asistente",
        tools_condition,
        {"tools": "herramientas", END: END},
    )
    builder.add_edge("herramientas", "asistente")

    # El checkpointer guarda y recupera el estado de cada thread_id.
    return builder.compile(checkpointer=checkpointer)


def crear_modelo_openai() -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    nombre_modelo = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=nombre_modelo, temperature=0)


def extraer_texto(mensaje: AnyMessage) -> str:
    contenido = mensaje.content
    if isinstance(contenido, str):
        return contenido

    partes: list[str] = []
    for bloque in contenido:
        if isinstance(bloque, str):
            partes.append(bloque)
        elif isinstance(bloque, dict) and isinstance(bloque.get("text"), str):
            partes.append(bloque["text"])
    return "\n".join(partes)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Chatbot de soporte con memoria guardada en SQLite."
    )
    parser.add_argument(
        "--thread-id",
        help="ID de una conversación existente; si se omite, empieza una nueva.",
    )
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("Define OPENAI_API_KEY para iniciar el chatbot.", file=sys.stderr)
        return 1

    # Activa la deserialización estricta recomendada para proteger el checkpoint.
    os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"

    # Sin --thread-id empieza otra conversación con un identificador único.
    thread_id = args.thread_id or str(uuid4())
    # LangGraph usa esta configuración para guardar y recuperar la memoria correcta.
    config = {"configurable": {"thread_id": thread_id}}

    try:
        with SqliteSaver.from_conn_string(ARCHIVO_BD) as checkpointer:
            grafo = crear_grafo(crear_modelo_openai(), checkpointer)
            print(f"ID de conversación: {thread_id}")
            print("Escribe 'salir' para terminar.")
            if args.thread_id:
                print("Se intentará continuar la conversación guardada con ese ID.")

            while True:
                try:
                    texto = input("Tú: ").strip()
                except EOFError:
                    print()
                    break

                if texto.lower() in {"salir", "exit", "quit"}:
                    break
                if not texto:
                    continue

                try:
                    # Solo enviamos el mensaje nuevo; el checkpointer recupera el historial.
                    resultado = grafo.invoke(
                        {"messages": [HumanMessage(content=texto)]},
                        config=config,
                    )
                except OpenAIError as error:
                    print(f"No se pudo consultar el modelo: {error}", file=sys.stderr)
                    return 1

                print(f"Asistente: {extraer_texto(resultado['messages'][-1])}")
    except OpenAIError as error:
        print(f"No se pudo iniciar el modelo: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
