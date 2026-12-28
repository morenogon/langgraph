import os
import sys
from typing import Annotated, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from openai import OpenAIError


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


def crear_grafo(modelo: BaseChatModel):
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
    return builder.compile()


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
    if not os.environ.get("OPENAI_API_KEY"):
        print("Define OPENAI_API_KEY para iniciar el chatbot.", file=sys.stderr)
        return 1

    grafo = crear_grafo(crear_modelo_openai())
    historial: list[AnyMessage] = []
    print("Chatbot de soporte. Escribe 'salir' para terminar.")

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

        historial.append(HumanMessage(content=texto))
        try:
            resultado = grafo.invoke({"messages": historial})
        except OpenAIError as error:
            print(f"No se pudo consultar el modelo: {error}", file=sys.stderr)
            return 1

        historial = resultado["messages"]
        print(f"Asistente: {extraer_texto(historial[-1])}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
