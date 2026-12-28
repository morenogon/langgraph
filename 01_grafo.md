# 01 - Asistente de soporte con LangGraph

## Leyenda de las gráficas

- **Gráfica del flujo:** 🟣 inicio y fin; 🔵 nodo `responder`; 🟢 modo fijo;
  🟣 modo modelo.
- **Gráfica del estado:** ⚫ estado inicial; 🔵 mensajes y nodo; 🟠 contador de
  herramientas; 🔴 errores.
- **Gráfica de actualización:** ⚫ estado; 🟣 actualización; 🟢 reductor
  `add_messages`; 🔴 errores.

## Flujo

El modo se elige antes de compilar el grafo. Los puntos `START` y `END` marcan
la entrada y salida; el único nodo de procesamiento se llama `responder`:

```mermaid
flowchart TD
    START(("START")) -->|"arista 1"| R["NODO: responder"]
    R -->|"arista 2"| END(("END"))

    subgraph "Contenido de responder"
        RF["Modo fijo:<br/>responder_fijo"]
        RM["Modo modelo:<br/>crear_nodo_modelo(modelo)<br/>y llamar a invoke()"]
    end

    R -.->|"se usa cuando<br/>--modo fijo"| RF
    R -.->|"se usa cuando<br/>--modo modelo"| RM

    style START fill:#4f46e5,color:#ffffff,stroke:#312e81,stroke-width:2px
    style END fill:#4f46e5,color:#ffffff,stroke:#312e81,stroke-width:2px
    style R fill:#0284c7,color:#ffffff,stroke:#075985,stroke-width:3px
    style RF fill:#059669,color:#ffffff,stroke:#065f46,stroke-width:2px
    style RM fill:#7c3aed,color:#ffffff,stroke:#5b21b6,stroke-width:2px
```

El grafo ejecuta las aristas en orden: comienza en `START`, entra una sola vez
en `responder` y termina al llegar a `END`. El modo no crea otro grafo ni otros
nodos; solo selecciona qué función se ejecutará dentro de `responder`.

### Estado que entra y sale del nodo

Antes de ejecutar el grafo, `main()` entrega el estado inicial:

```mermaid
flowchart TD
    EI["Estado inicial"] --> M1["messages<br/>HumanMessage con el mensaje"]
    EI --> T1["tool_calls = 0"]
    EI --> ER1["errors = []"]

    M1 -->|"entra en"| N["NODO responder"]
    T1 -->|"entra en"| N
    ER1 -->|"entra en"| N

    N -->|"add_messages incorpora<br/>la respuesta"| M2["messages<br/>mensaje del usuario + respuesta"]
    N -->|"no se modifica"| T2["tool_calls = 0"]
    N -->|"modo fijo: []<br/>modo modelo sin error: []<br/>modo modelo con error: [texto]"| ER2["errors"]

    style EI fill:#0f172a,color:#ffffff,stroke:#020617,stroke-width:2px
    style M1 fill:#0284c7,color:#ffffff,stroke:#075985
    style T1 fill:#d97706,color:#ffffff,stroke:#92400e
    style ER1 fill:#dc2626,color:#ffffff,stroke:#991b1b
    style N fill:#0284c7,color:#ffffff,stroke:#075985,stroke-width:3px
    style M2 fill:#0284c7,color:#ffffff,stroke:#075985
    style T2 fill:#d97706,color:#ffffff,stroke:#92400e
    style ER2 fill:#dc2626,color:#ffffff,stroke:#991b1b
```

Los nodos reciben el estado completo y devuelven solo las claves que quieren
actualizar. Gracias al reductor `add_messages`, `messages` combina el historial
existente con el mensaje nuevo:

```mermaid
flowchart TD
    H["Estado actual"] --> U["ActualizacionEstado"]
    U -->|"messages"| AM["add_messages"]
    AM -->|"resultado"| NF["Nuevo estado final"]
    U -->|"errors"| ER["Reemplazo de la clave<br/>porque errors no tiene reductor"]
    ER --> NF

    style H fill:#0f172a,color:#ffffff,stroke:#020617
    style U fill:#7c3aed,color:#ffffff,stroke:#5b21b6
    style AM fill:#059669,color:#ffffff,stroke:#065f46
    style NF fill:#0f172a,color:#ffffff,stroke:#020617
    style ER fill:#dc2626,color:#ffffff,stroke:#991b1b
```

## Explicación del código

El archivo [`01_grafo.py`](./01_grafo.py) se organiza en importaciones, tipos,
nodos, construcción del grafo y punto de entrada del programa.

### Importaciones

Las principales dependencias son:

- `argparse`: lee las opciones de terminal `--modo` y el mensaje.
- `TypedDict`, `Literal` y `Annotated`: describen y tipan el estado y el modo.
- `BaseChatModel`, `HumanMessage`, `AIMessage` y `AnyMessage`: representan el
  modelo y los mensajes del usuario o del asistente.
- `StateGraph`, `START` y `END`: permiten definir los nodos y las conexiones del
  grafo.
- `add_messages`: reductor que combina correctamente los mensajes nuevos con el
  historial existente.
- `OpenAIError`: permite capturar errores producidos por la API de OpenAI.

### Estado compartido

```python
class Estado(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_calls: int
    errors: list[str]
```

El estado describe la información que viaja por el grafo:

- `messages` contiene el historial completo. `Annotated` indica que las nuevas
  entradas deben pasar por `add_messages`, evitando sustituir los mensajes
  anteriores.
- `tool_calls` reserva un contador para posibles llamadas a herramientas.
  Actualmente permanece en `0`.
- `errors` almacena mensajes de error. Si la llamada al modelo falla, se añade
  aquí una descripción en lugar de inventar una respuesta.

`ActualizacionEstado` usa `total=False`, por lo que cada nodo puede devolver
solo las claves que modifica:

```python
class ActualizacionEstado(TypedDict, total=False):
    messages: list[AnyMessage]
    tool_calls: int
    errors: list[str]
```

`Modo = Literal["fijo", "modelo"]` limita a esos dos el valor aceptado para
determinar la respuesta.

### Nodo de respuesta fija

```python
def responder_fijo(_: Estado) -> ActualizacionEstado:
    return {
        "messages": [
            AIMessage(content="Hola, soy tu asistente de soporte. ¿En qué puedo ayudarte?")
        ]
    }
```

Este nodo no usa el estado recibido, por eso recibe `_: Estado`. Devuelve un
único `AIMessage`; `add_messages` lo incorpora al final del historial. Es útil
para probar LangGraph sin API ni acceso a Internet.

### Nodo que usa el modelo

`crear_nodo_modelo` recibe una instancia de `BaseChatModel` y crea una función
cerrada sobre ella:

```python
def crear_nodo_modelo(modelo: BaseChatModel):
    def responder(estado: Estado) -> ActualizacionEstado:
        try:
            respuesta = modelo.invoke(estado["messages"])
        except OpenAIError as error:
            return {"errors": [f"No se pudo consultar el modelo: {error}"]}
        return {"messages": [respuesta]}

    return responder
```

El nodo pasa todo el historial al método `invoke`, no solo el mensaje más nuevo.
Así el modelo puede ver el contexto completo de la conversación.

Si la llamada falla con `OpenAIError`, devuelve un error dentro del estado. Si
termina correctamente, devuelve la respuesta de tipo `AIMessage`, que
`add_messages` añade al historial.

### Construcción del grafo

```python
builder = StateGraph(Estado)
builder.add_node("responder", nodo_respuesta)
builder.add_edge(START, "responder")
builder.add_edge("responder", END)
return builder.compile()
```

`crear_grafo` elige el nodo según el modo:

1. En `modo="fijo"` utiliza `responder_fijo`.
2. En `modo="modelo"` utiliza el nodo creado con el modelo proporcionado.
3. Si se solicita el modo modelo sin pasar una instancia, lanza `ValueError`.

`StateGraph(Estado)` crea el grafo con el esquema anterior. Las instrucciones
añadidas al constructor indican:

- `START -> responder`: el grafo comienza ejecutando el nodo `responder`.
- `responder -> END`: la ejecución finaliza al terminar el nodo.

Finalmente, `compile()` transforma la definición en un grafo ejecutable.

### Creación del modelo de OpenAI

```python
def crear_modelo_openai() -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    nombre_modelo = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=nombre_modelo, temperature=0)
```

La importación de `ChatOpenAI` se realiza dentro de la función para que el modo
fijo no dependa de su inicialización. El modelo usa `gpt-4o-mini` por defecto y
permite sustituirlo mediante `OPENAI_MODEL`. `temperature=0` reduce la variedad
de las respuestas.

### Ejecución y ejecución inicial

`main()` configura `argparse` y ofrece dos argumentos:

- `--modo fijo` o `--modo modelo`; el modo fijo es el predeterminado.
- `mensaje`: texto opcional que se enviará al grafo.

En el modo modelo, el programa comprueba `OPENAI_API_KEY`. Si no existe,
termina con código `1` y muestra una instrucción por stderr antes de construir
el grafo.

Después se ejecuta:

```python
resultado = graph.invoke(
    {
        "messages": [HumanMessage(content=args.mensaje)],
        "tool_calls": 0,
        "errors": [],
    }
)
```

El diccionario anterior es el estado inicial. LangGraph incorpora el
`HumanMessage` al historial y ejecuta `START -> responder -> END`.

El resultado final se interpreta así:

- Si `resultado["errors"]` contiene errores, los imprime por stderr y devuelve
  código `1`.
- Si no hay errores, imprime el contenido del último mensaje y el número de
  llamadas a herramientas.

La expresión `if __name__ == "__main__"` permite usar el archivo como programa
desde la terminal. Al ejecutarlo, `main()` devuelve un código de salida que
`SystemExit` comunica al sistema operativo.

## Qué hace el ejemplo

[`01_grafo.py`](./01_grafo.py) construye el grafo con `StateGraph` y conecta
`START → responder → END`. El estado `Estado` contiene:

- `messages`: historial de mensajes. El reductor `add_messages` agrega la
  respuesta del asistente sin reemplazar el mensaje del usuario.
- `tool_calls`: contador reservado para herramientas. En esta etapa no hay
  herramientas, así que el valor permanece en `0`.
- `errors`: errores de la llamada al proveedor, si los hay.

Hay dos modos ejecutables para conservar la progresión didáctica en el mismo
código:

1. `fijo` (predeterminado): el nodo responde con un texto constante; no necesita
   clave ni llamada de red.
2. `modelo`: el nodo envía el historial a OpenAI usando `gpt-4o-mini` por
   defecto. Se puede cambiar el modelo mediante `OPENAI_MODEL`. Los errores de
   API se guardan en `errors`, se muestran por stderr y terminan el programa con
   un código distinto de cero; no se sustituyen por una respuesta ficticia.

## Requisitos y preparación

- Python 3.10 o posterior.
- Una clave de API de OpenAI solo para el modo `modelo`.

Abre esta carpeta en VS Code y selecciona `.venv` mediante **Python: Select
Interpreter**. Para crear el entorno e instalar las dependencias:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

En Windows, activa el entorno con `.venv\Scripts\activate`.

## Ejecución

Respuesta fija, sin credenciales:

```bash
python 01_grafo.py
python 01_grafo.py --modo fijo "No puedo iniciar sesión"
```

Respuesta real del modelo (macOS/Linux):

```bash
export OPENAI_API_KEY="tu-clave"
python 01_grafo.py --modo modelo "No puedo iniciar sesión"
```

En PowerShell:

```powershell
$env:OPENAI_API_KEY = "tu-clave"
python 01_grafo.py --modo modelo "No puedo iniciar sesión"
```

Para seleccionar otro modelo, define `OPENAI_MODEL` antes de ejecutar. No
incluyas la clave en el código ni la compartas.
