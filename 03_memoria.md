# 03 - Chatbot con memoria persistente

## Leyenda de la gráfica

- 🟣 Inicio y final del grafo.
- 🔵 El asistente, que también puede llamar a herramientas.
- 🟠 La decisión de si hace falta una herramienta.
- 🟢 La ejecución de la herramienta.
- ⚫ El identificador y la base de datos SQLite que conservan la conversación.

## Diagrama de flujo

```mermaid
flowchart TD
    INICIO((START)) --> ID["thread_id<br/>identifica esta conversación"]
    ID --> INVOKE["graph.invoke()<br/>recibe el nuevo mensaje"]
    INVOKE --> ASISTENTE["Asistente<br/>instrucciones + historial"]
    ASISTENTE --> DECISION{"¿Solicita una herramienta?"}
    DECISION -->|"Sí"| HERRAMIENTA["ToolNode<br/>consultar_estado_pedido"]
    HERRAMIENTA -->|"resultado vuelve al modelo"| ASISTENTE
    DECISION -->|"No: ya puede responder"| FIN((END))

    ASISTENTE -. "guarda el estado" .-> SQLITE[("SqliteSaver<br/>conversaciones.sqlite")]
    HERRAMIENTA -. "guarda el estado" .-> SQLITE
    SQLITE -. "al continuar, carga el estado<br/>del mismo thread_id" .-> INVOKE

    style INICIO fill:#4f46e5,color:#ffffff,stroke:#312e81,stroke-width:2px
    style FIN fill:#4f46e5,color:#ffffff,stroke:#312e81,stroke-width:2px
    style ID fill:#0f172a,color:#ffffff,stroke:#020617,stroke-width:2px
    style INVOKE fill:#0f172a,color:#ffffff,stroke:#020617,stroke-width:2px
    style ASISTENTE fill:#0284c7,color:#ffffff,stroke:#075985,stroke-width:3px
    style DECISION fill:#d97706,color:#ffffff,stroke:#92400e,stroke-width:2px
    style HERRAMIENTA fill:#059669,color:#ffffff,stroke:#065f46,stroke-width:2px
    style SQLITE fill:#334155,color:#ffffff,stroke:#0f172a,stroke-width:2px
```

Las flechas continuas muestran el recorrido del grafo. Las flechas de puntos
representan el guardado y la recuperación de memoria: SQLite guarda el estado
con cada `thread_id`. Cuando el programa vuelve a llamar a `invoke()` con el
mismo ID, LangGraph carga ese historial antes de procesar el nuevo mensaje.

## Qué significa «memoria» aquí

[`03_memoria.py`](./03_memoria.py) parte del chatbot con herramientas y añade un
**checkpointer**. Un checkpointer guarda copias del estado del grafo, llamadas
*checkpoints*. En este ejemplo, el estado contiene el historial de mensajes.

El almacenamiento es un archivo SQLite llamado `conversaciones.sqlite`. El
programa lo conserva al cerrarse; no es lo mismo que una lista de Python, que
desaparece al terminar el proceso.

## Cómo funciona el código

### 1. Estado con historial

```python
class Estado(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

`messages` es la conversación. `add_messages` le indica a LangGraph que añada
los mensajes nuevos al historial guardado, en vez de reemplazarlo.

### 2. Compilar el grafo con `SqliteSaver`

`SqliteSaver` conecta LangGraph con SQLite. En `main()` se abre el archivo:

```python
with SqliteSaver.from_conn_string(ARCHIVO_BD) as checkpointer:
    grafo = crear_grafo(modelo, checkpointer)
```

El bloque `with` mantiene la conexión abierta durante la conversación y la cierra
al salir. `crear_grafo()` pasa el checkpointer a `builder.compile(...)`, para que
LangGraph guarde el estado después de ejecutar sus nodos. El código activa
también la deserialización estricta recomendada por el paquete para checkpoints.

### 3. Una conversación por `thread_id`

Cada llamada al grafo recibe una configuración:

```python
config = {"configurable": {"thread_id": thread_id}}
resultado = grafo.invoke(
    {"messages": [HumanMessage(content=texto)]},
    config=config,
)
```

El `thread_id` es una etiqueta que LangGraph usa para buscar el estado correcto
en SQLite:

- Si ejecutas el programa sin opciones, crea un ID nuevo con `uuid4()`. Así
  empieza una conversación separada.
- Para continuar una conversación, vuelve a ejecutar el programa con su mismo
  ID usando `--thread-id`.
- Un ID distinto selecciona otro historial; los mensajes de conversaciones
  diferentes no se mezclan.

No hace falta cargar ni volver a enviar la lista de mensajes en el código:
`SqliteSaver` recupera el estado anterior para ese ID y `add_messages` incorpora
el nuevo mensaje.

### 4. El asistente y la herramienta

El asistente recibe las instrucciones de soporte y el historial recuperado. La
arista condicional `tools_condition` mira si la respuesta del modelo contiene
una llamada a herramienta:

- Si la contiene, `ToolNode` ejecuta `consultar_estado_pedido` y devuelve el
  resultado al asistente.
- Si no la contiene, el grafo termina en `END`.

La consulta de pedidos sigue usando datos de demostración, no un servicio real.

## Instalar y ejecutar

La dependencia `langgraph-checkpoint-sqlite` se añadió a
[`requirements.txt`](./requirements.txt). Activa el entorno virtual e instala
las dependencias:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

En PowerShell, activa el entorno con `.venv\Scripts\Activate.ps1`.

Define la clave de OpenAI y ejecuta el chatbot. Se mostrará el ID que debes
guardar si quieres retomar esta conversación:

```bash
export OPENAI_API_KEY="tu-clave"
python 03_memoria.py
```

En PowerShell:

```powershell
$env:OPENAI_API_KEY = "tu-clave"
python 03_memoria.py
```

Para continuar después de cerrar el programa, vuelve a ejecutar el script con el
ID que mostró:

```bash
python 03_memoria.py --thread-id "pega-aqui-el-id"
```

Para comenzar otra conversación, omite `--thread-id`; el programa generará otro.
Usa el mismo archivo `conversaciones.sqlite` y ejecuta el programa desde la misma
carpeta para encontrar los datos guardados.

## Prueba manual de memoria y separación

1. Ejecuta `python 03_memoria.py --thread-id practica-a`, comparte un dato de
   prueba y escribe `salir`.
2. Ejecuta `python 03_memoria.py --thread-id practica-b` y comprueba que esa
   conversación no conoce el dato de la primera. Después, escribe `salir`.
3. Vuelve a ejecutar con `python 03_memoria.py --thread-id practica-a` y pregunta
   por el dato que compartiste. Esta vez el asistente puede recuperar el
   historial guardado de `practica-a`.

## Importante: el ID no autentica al usuario

`thread_id` separa conversaciones, pero **no es una contraseña ni demuestra
quién es el usuario**. En una aplicación real hay que autenticar al usuario y
comprobar en el servidor que tiene permiso para acceder a cada conversación. No
permitas que alguien elija un ID ajeno para leer o modificar su estado.

La base de datos contiene historial de conversación: mantenla privada y no la
incluyas en repositorios públicos.
