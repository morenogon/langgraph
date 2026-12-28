import argparse
import os
import sys
from typing import Annotated, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from openai import OpenAIError


class Estado(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_calls: int
    errors: list[str]


class ActualizacionEstado(TypedDict, total=False):
    messages: list[AnyMessage]
    tool_calls: int
    errors: list[str]


Modo = Literal["fijo", "modelo"]


def responder_fijo(_: Estado) -> ActualizacionEstado:
    return {
        "messages": [
            AIMessage(content="Hola, soy tu asistente de soporte. ¿En qué puedo ayudarte?")
        ]
    }


def crear_nodo_modelo(modelo: BaseChatModel):
    def responder(estado: Estado) -> ActualizacionEstado:
        try:
            respuesta = modelo.invoke(estado["messages"])
        except OpenAIError as error:
            return {"errors": [f"No se pudo consultar el modelo: {error}"]}
        return {"messages": [respuesta]}

    return responder


def crear_grafo(modo: Modo, modelo: BaseChatModel | None = None):
    if modo == "fijo":
        nodo_respuesta = responder_fijo
    elif modelo is not None:
        nodo_respuesta = crear_nodo_modelo(modelo)
    else:
        raise ValueError("El modo 'modelo' necesita un modelo de chat.")

    builder = StateGraph(Estado)
    builder.add_node("responder", nodo_respuesta)
    builder.add_edge(START, "responder")
    builder.add_edge("responder", END)
    return builder.compile()


def crear_modelo_openai() -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    nombre_modelo = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=nombre_modelo, temperature=0)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ejecuta un asistente de soporte sencillo con LangGraph."
    )
    parser.add_argument(
        "--modo",
        choices=("fijo", "modelo"),
        default="fijo",
        help="Respuesta fija para probar o respuesta generada por OpenAI.",
    )
    parser.add_argument(
        "mensaje",
        nargs="?",
        default="Necesito ayuda con mi cuenta.",
        help="Mensaje que se enviará al asistente.",
    )
    args = parser.parse_args()

    modelo = None
    if args.modo == "modelo":
        if not os.environ.get("OPENAI_API_KEY"):
            print("Define OPENAI_API_KEY para usar el modo modelo.", file=sys.stderr)
            return 1
        modelo = crear_modelo_openai()

    graph = crear_grafo(args.modo, modelo)
    resultado = graph.invoke(
        {
            "messages": [HumanMessage(content=args.mensaje)],
            "tool_calls": 0,
            "errors": [],
        }
    )

    if resultado["errors"]:
        for error in resultado["errors"]:
            print(error, file=sys.stderr)
        return 1

    print(resultado["messages"][-1].content)
    print(f"Llamadas a herramientas: {resultado['tool_calls']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
