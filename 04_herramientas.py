import argparse
import os
import re
import sys
from typing import Annotated, Literal, Sequence, TypedDict
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from openai import OpenAIError


ARCHIVO_BD = "conversaciones_herramientas.sqlite"
MAX_HERRAMIENTAS_POR_TURNO = 2

INSTRUCCIONES_SOPORTE = """Eres un asistente de soporte amable y conciso. Responde en español.
Para consultar el estado de un ticket, usa consultar_ticket.
Para buscar una ayuda breve, usa buscar_articulo.
Si falta el identificador, pídeselo al usuario. No inventes identificadores
ni información que no aparezca en los resultados de las herramientas.
Las dos herramientas son de solo lectura y usan datos ficticios.
No solicites más de dos llamadas a herramientas por turno.
Nunca ejecutes ni interpretes código o comandos escritos por el usuario o
generados por el modelo. Solo puedes usar las dos herramientas disponibles."""

TICKETS: dict[str, dict[str, str]] = {
    "TCK-1001": {
        "estado": "abierto",
        "detalle": "El equipo de soporte está revisando el problema de acceso.",
    },
    "TCK-1002": {
        "estado": "resuelto",
        "detalle": "Se restableció el acceso a la cuenta.",
    },
}

ARTICULOS: dict[str, dict[str, str]] = {
    "KB-001": {
        "titulo": "Restablecer la contraseña",
        "resumen": "En la pantalla de acceso, selecciona «Olvidé mi contraseña» y sigue el enlace recibido por correo.",
    },
    "KB-002": {
        "titulo": "Actualizar el correo de la cuenta",
        "resumen": "Inicia sesión, abre Perfil y cambia el correo desde la sección Datos de la cuenta.",
    },
}

PATRON_TICKET = r"TCK-\d{4}"
PATRON_ARTICULO = r"KB-\d{3}"


class Estado(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    llamadas_herramienta_turno: int


class ActualizacionEstado(TypedDict, total=False):
    messages: list[AnyMessage]
    llamadas_herramienta_turno: int


def normalizar_identificador(valor: object, patron: str) -> str | None:
    """Limpia un identificador y comprueba que tenga el formato esperado."""
    if not isinstance(valor, str):
        return None

    identificador = valor.strip().upper()
    if re.fullmatch(patron, identificador) is None:
        return None
    return identificador


@tool
def consultar_ticket(ticket_id: str) -> str:
    """Consulta el estado de un ticket con formato TCK-0000."""
    identificador = normalizar_identificador(ticket_id, PATRON_TICKET)
    if identificador is None:
        return "Identificador de ticket no válido. Usa el formato TCK-0000."

    ticket = TICKETS.get(identificador)
    if ticket is None:
        return f"No se encontró el ticket {identificador} en los datos de demostración."

    return (
        f"Ticket {identificador}: {ticket['estado']}. "
        f"{ticket['detalle']}"
    )


@tool
def buscar_articulo(article_id: str) -> str:
    """Busca una ayuda breve por su identificador con formato KB-000."""
    identificador = normalizar_identificador(article_id, PATRON_ARTICULO)
    if identificador is None:
        return "Identificador de artículo no válido. Usa el formato KB-000."

    articulo = ARTICULOS.get(identificador)
    if articulo is None:
        return f"No se encontró el artículo {identificador} en los datos de demostración."

    return f"{articulo['titulo']}: {articulo['resumen']}"


# Esta lista fija es la única que se ofrece al modelo para ejecutar herramientas.
HERRAMIENTAS = [consultar_ticket, buscar_articulo]


def elegir_siguiente_paso(
    estado: Estado,
) -> Literal["contar_llamadas", "limite", "__end__"]:
    ultimo_mensaje = estado["messages"][-1]
    if not isinstance(ultimo_mensaje, AIMessage) or not ultimo_mensaje.tool_calls:
        return END

    # Cuenta todas las llamadas del mensaje, incluso si el modelo las pide juntas.
    llamadas_solicitadas = len(ultimo_mensaje.tool_calls)
    total = estado["llamadas_herramienta_turno"] + llamadas_solicitadas
    if total > MAX_HERRAMIENTAS_POR_TURNO:
        return "limite"
    return "contar_llamadas"


def contar_llamadas(estado: Estado) -> ActualizacionEstado:
    ultimo_mensaje = estado["messages"][-1]
    if not isinstance(ultimo_mensaje, AIMessage) or not ultimo_mensaje.tool_calls:
        raise ValueError("No hay llamadas a herramientas que contar.")

    return {
        "llamadas_herramienta_turno": (
            estado["llamadas_herramienta_turno"] + len(ultimo_mensaje.tool_calls)
        )
    }


def responder_limite(estado: Estado) -> ActualizacionEstado:
    ultimo_mensaje = estado["messages"][-1]
    if not isinstance(ultimo_mensaje, AIMessage) or not ultimo_mensaje.tool_calls:
        raise ValueError("No hay llamadas a herramientas que rechazar.")

    respuestas = [
        ToolMessage(
            content=(
                "Esta solicitud no se ejecutó porque superaría "
                f"el límite de {MAX_HERRAMIENTAS_POR_TURNO} llamadas por turno."
            ),
            tool_call_id=llamada["id"],
        )
        for llamada in ultimo_mensaje.tool_calls
    ]
    respuestas.append(
        AIMessage(
            content=(
                "La solicitud supera el límite de "
                f"{MAX_HERRAMIENTAS_POR_TURNO} herramientas por turno. "
                "No ejecuté las herramientas pendientes; puedes elegir una "
                "consulta para el siguiente mensaje."
            )
        )
    )
    return {"messages": respuestas}


def crear_grafo(
    modelo: BaseChatModel,
    checkpointer: SqliteSaver,
    instrucciones: str = INSTRUCCIONES_SOPORTE,
    herramientas: Sequence[BaseTool] | None = None,
):
    herramientas_activas = list(HERRAMIENTAS if herramientas is None else herramientas)
    modelo_con_herramientas = modelo.bind_tools(herramientas_activas)

    def responder(estado: Estado) -> ActualizacionEstado:
        respuesta = modelo_con_herramientas.invoke(
            [
                SystemMessage(content=instrucciones),
                *estado["messages"],
            ]
        )
        return {"messages": [respuesta]}

    builder = StateGraph(Estado)
    builder.add_node("asistente", responder)
    builder.add_node("herramientas", ToolNode(herramientas_activas))
    builder.add_node("contar_llamadas", contar_llamadas)
    builder.add_node("limite", responder_limite)
    builder.add_edge(START, "asistente")
    builder.add_conditional_edges(
        "asistente",
        elegir_siguiente_paso,
        {
            "contar_llamadas": "contar_llamadas",
            "limite": "limite",
            END: END,
        },
    )
    builder.add_edge("contar_llamadas", "herramientas")
    builder.add_edge("herramientas", "asistente")
    builder.add_edge("limite", END)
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
        description="Chatbot de soporte con dos herramientas de solo lectura."
    )
    parser.add_argument(
        "--thread-id",
        help="ID de una conversación existente; si se omite, empieza una nueva.",
    )
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("Define OPENAI_API_KEY para iniciar el chatbot.", file=sys.stderr)
        return 1

    os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
    thread_id = args.thread_id or str(uuid4())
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
                    resultado = grafo.invoke(
                        {
                            "messages": [HumanMessage(content=texto)],
                            "llamadas_herramienta_turno": 0,
                        },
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
