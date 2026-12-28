import argparse
from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class Estado(TypedDict):
    texto: str


def limpiar_texto(estado: Estado) -> dict[str, str]:
    return {"texto": " ".join(estado["texto"].split()).strip()}


def preparar_saludo(estado: Estado) -> dict[str, str]:
    return {"texto": f"Hola, {estado['texto']}!"}


builder = StateGraph(Estado)
builder.add_node("limpiar_texto", limpiar_texto)
builder.add_node("preparar_saludo", preparar_saludo)
builder.add_edge(START, "limpiar_texto")
builder.add_edge("limpiar_texto", "preparar_saludo")
builder.add_edge("preparar_saludo", END)
graph = builder.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta un grafo LangGraph sencillo")
    parser.add_argument(
        "texto",
        nargs="?",
        default="LangGraph desde VS Code",
        help="Texto para incluir en el saludo",
    )
    args = parser.parse_args()

    resultado = graph.invoke({"texto": args.texto})
    print(resultado["texto"])


if __name__ == "__main__":
    main()
