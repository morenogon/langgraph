# 04 - Dos herramientas de soporte

## Leyenda de la gráfica

- 🟣 Inicio y fin del grafo.
- 🔵 Nodo que llama al modelo.
- 🟠 Decisión condicional.
- 🟢 Herramienta de solo lectura.
- 🔴 Límite de llamadas del turno.
- ⚫ Memoria guardada por conversación.

## Diagrama de flujo

```mermaid
flowchart TD
    INICIO((START)) --> ID["thread_id<br/>separa las conversaciones"]
    ID --> INVOKE["graph.invoke()<br/>mensaje + historial"]
    INVOKE --> ASISTENTE["Asistente<br/>elige si llama a una herramienta"]
    ASISTENTE --> DECISION{"¿Solicita una herramienta?"}
    DECISION -->|"Sí, dentro del máximo"| CONTAR["Registrar llamadas<br/>solicitadas en el turno"]
    CONTAR --> HERRAMIENTA["ToolNode<br/>consultar_ticket / buscar_articulo"]
    HERRAMIENTA -->|"resultado vuelve al modelo"| ASISTENTE
    DECISION -->|"No: puede responder"| FIN((END))
    DECISION -->|"Superaría el máximo"| LIMITE["Rechazar las llamadas extra<br/>y explicar el límite"]
    LIMITE --> FIN

    ASISTENTE -. "guarda el estado" .-> SQLITE[("SqliteSaver<br/>conversaciones_herramientas.sqlite")]
    SQLITE -. "recupera el hilo indicado" .-> INVOKE

    style INICIO fill:#4f46e5,color:#ffffff,stroke:#312e81,stroke-width:2px
    style FIN fill:#4f46e5,color:#ffffff,stroke:#312e81,stroke-width:2px
    style ID fill:#0f172a,color:#ffffff,stroke:#020617,stroke-width:2px
    style INVOKE fill:#0f172a,color:#ffffff,stroke:#020617,stroke-width:2px
    style ASISTENTE fill:#0284c7,color:#ffffff,stroke:#075985,stroke-width:3px
    style DECISION fill:#d97706,color:#ffffff,stroke:#92400e,stroke-width:2px
    style CONTAR fill:#d97706,color:#ffffff,stroke:#92400e
    style HERRAMIENTA fill:#059669,color:#ffffff,stroke:#065f46,stroke-width:2px
    style LIMITE fill:#dc2626,color:#ffffff,stroke:#991b1b,stroke-width:2px
    style SQLITE fill:#334155,color:#ffffff,stroke:#0f172a,stroke-width:2px
```

Las flechas continuas muestran la ejecución. El asistente puede escoger una de
las dos herramientas; el resultado vuelve al modelo para que redacte la
respuesta. Si no necesita ninguna, el grafo termina. Si la solicitud supera el
límite, el programa no ejecuta esas llamadas y termina con un aviso. Las flechas
de puntos representan la memoria SQLite del paso anterior: conserva el historial
asociado al `thread_id`.

## Qué vamos a construir

En [`04_herramientas.py`](./04_herramientas.py) añadimos dos herramientas
pequeñas para practicar:

1. `consultar_ticket` busca el estado y un detalle del ticket.
2. `buscar_articulo` busca el título y una ayuda breve.

Los datos están escritos en dos diccionarios de Python (`TICKETS` y
`ARTICULOS`). Son ficticios y el programa no cambia esos datos. Ambas funciones
solo buscan y devuelven información; no modifican tickets ni ejecutan acciones.

Esta parte también conserva la memoria SQLite del ejemplo anterior. Se usa otro
archivo, `conversaciones_herramientas.sqlite`, para que las pruebas de esta
lección no mezclen su historial con el del chatbot anterior.

## Cómo funcionan las herramientas

### Consultar un ticket

```python
@tool
def consultar_ticket(ticket_id: str) -> str:
    identificador = normalizar_identificador(ticket_id, PATRON_TICKET)
    if identificador is None:
        return "Identificador de ticket no válido. Usa el formato TCK-0000."

    ticket = TICKETS.get(identificador)
    if ticket is None:
        return f"No se encontró el ticket {identificador} en los datos de demostración."
```

`@tool` convierte la función de Python en una herramienta que el modelo puede
solicitar. El identificador debe tener el formato `TCK-` seguido de cuatro
dígitos, por ejemplo `TCK-1001`. La herramienta distingue dos casos:

- Si el formato no es válido, devuelve un mensaje de ayuda.
- Si el formato es correcto pero no existe en el diccionario, informa que no lo
  encontró. `dict.get()` permite comprobarlo sin provocar un `KeyError`.

### Buscar un artículo

`buscar_articulo` sigue la misma idea, pero acepta identificadores `KB-` con
tres dígitos, como `KB-001`. Si lo encuentra, devuelve el título y el resumen
breve del artículo.

La función `normalizar_identificador` comprueba que el argumento sea texto,
quita espacios de los extremos, convierte letras a mayúsculas y verifica el
formato con una expresión regular fija. Así, ` tck-1001 ` se normaliza a
`TCK-1001`. La expresión regular está escrita en el programa; nunca proviene
del modelo. Además, la anotación `ticket_id: str` forma parte del esquema de la
herramienta. Si LangGraph recibe otro tipo de dato, `ToolNode` crea un mensaje de
error de validación y se lo devuelve al asistente en vez de llamar a la función.

## Máximo de llamadas por turno

El estado también lleva `llamadas_herramienta_turno`. Cada vez que el usuario
envía un mensaje, `main()` empieza ese contador en cero. Antes de ejecutar
`ToolNode`, la función `elegir_siguiente_paso` cuenta cuántas llamadas pide el
modelo y comprueba el total:

- Si la respuesta directa no pide herramientas, el grafo termina.
- Si la solicitud cabe dentro del máximo de dos, el nodo
  `contar_llamadas` actualiza el contador y `ToolNode` ejecuta las funciones.
- Si una llamada más superaría el máximo, `responder_limite` no ejecuta esas
  herramientas. Añade un resultado de rechazo para cada llamada pendiente y una
  respuesta final, sin volver a invocar el modelo.

El control cuenta también llamadas simultáneas dentro del mismo mensaje del
modelo. Si un grupo completo excede lo que queda disponible, se rechaza ese
grupo entero en vez de ejecutar algunas llamadas arbitrariamente. Las llamadas
con argumentos inválidos o que fallan también consumen parte del máximo.

## Cómo decide LangGraph qué herramienta usar

El código registra una lista explícita:

```python
HERRAMIENTAS = [consultar_ticket, buscar_articulo]
```

Esa lista se entrega tanto a `modelo.bind_tools(...)` como a `ToolNode`. El
modelo solo puede pedir una herramienta de la lista; `ToolNode` ejecuta las
funciones registradas. La conexión condicional `elegir_siguiente_paso` envía el
flujo al contador, al nodo de límite o a `END`. Después de una ejecución válida,
la arista de vuelta permite que el asistente lea el resultado y responda.

**No se ejecuta código ni comandos generados por el modelo.** El programa no
incluye `eval`, `exec`, una terminal ni una herramienta de ejecución de código.
El modelo puede solicitar únicamente las dos funciones de lectura definidas
arriba.

## Probarlo

Activa el entorno virtual, instala las dependencias y define `OPENAI_API_KEY`:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENAI_API_KEY="tu-clave"
python 04_herramientas.py
```

En PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:OPENAI_API_KEY = "tu-clave"
python 04_herramientas.py
```

Prueba estas consultas:

- «¿Cuál es el estado de TCK-1001?»
- «Busca el artículo KB-001 sobre restablecer la contraseña.»
- «Consulta el ticket TCK-9999.» — identificador válido, pero inexistente.
- «Busca el artículo KB-999.» — artículo no encontrado.
- «Busca el artículo XXX.» — formato de identificador no válido.

Al iniciar se muestra un `thread_id` nuevo. Para continuar esa conversación
después de cerrar el programa, vuelve a ejecutarlo con `--thread-id` y el mismo
identificador. Omitir la opción crea una conversación separada.

Las pruebas automáticas de las rutas simuladas se ejecutan con
`python -m unittest -v test_rutas_herramientas`. Consulta
[`05_pruebas_herramientas.md`](./05_pruebas_herramientas.md) para ver los casos
y resultados.

## Nota sobre seguridad

Las herramientas de esta práctica solo leen los diccionarios locales. No
conviertas el texto del modelo en comandos, SQL, rutas o código ejecutable. Si
más adelante agregas herramientas que cambien datos, valida sus permisos y
parámetros en el servidor; una petición del modelo no es una autorización.
