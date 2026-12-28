# 02 - Chatbot de soporte con herramientas

## Leyenda de la gráfica

- 🟣 Inicio y final del grafo.
- 🔵 Nodo del asistente.
- 🟠 Decisión condicional según si hay una llamada a herramienta.
- 🟢 Ejecución de la herramienta.

## Diagrama de flujo

El asistente recibe el historial y las instrucciones de soporte. Una arista
condicional comprueba si la respuesta del modelo contiene una llamada a una
herramienta:

```mermaid
flowchart TD
    INICIO((START)) --> ASISTENTE["Asistente<br/>instrucciones + historial"]
    ASISTENTE --> DECISION{"¿Solicita una herramienta?"}
    DECISION -->|"Sí: hay tool call"| HERRAMIENTA["ToolNode<br/>consultar_estado_pedido"]
    HERRAMIENTA -->|"resultado como ToolMessage"| ASISTENTE
    DECISION -->|"No: respuesta lista"| FIN((END))

    style INICIO fill:#4f46e5,color:#ffffff,stroke:#312e81,stroke-width:2px
    style FIN fill:#4f46e5,color:#ffffff,stroke:#312e81,stroke-width:2px
    style ASISTENTE fill:#0284c7,color:#ffffff,stroke:#075985,stroke-width:3px
    style DECISION fill:#d97706,color:#ffffff,stroke:#92400e,stroke-width:2px
    style HERRAMIENTA fill:#059669,color:#ffffff,stroke:#065f46,stroke-width:2px
```

La ruta `Sí` ejecuta la herramienta y devuelve su resultado al asistente, que
puede usarlo para redactar la respuesta. El ciclo continúa si el modelo solicita
otra herramienta. La ruta `No` termina el grafo.

## Qué hace el código

[`02_chatbot.py`](./02_chatbot.py) construye un chatbot interactivo que puede
responder directamente o pedir una herramienta:

- **Instrucciones de soporte:** el `SystemMessage` define el tono, los temas de
  ayuda y los datos sensibles que no debe solicitar. También indica cuándo
  consultar el estado de un pedido y prohíbe inventarlo.
- **Herramienta:** `consultar_estado_pedido` busca un identificador en un
  conjunto pequeño de datos locales. Es una herramienta de demostración; no
  consulta pedidos reales.
- **Decisión condicional:** `tools_condition` inspecciona el último mensaje del
  asistente. Si contiene llamadas a herramientas, el flujo va a `herramientas`;
  si no, va a `END`.
- **Ejecución y retorno:** `ToolNode` ejecuta la herramienta y añade su resultado
  al historial como `ToolMessage`. La arista de vuelta al asistente permite al
  modelo elaborar una respuesta con ese resultado.
- **Varios turnos:** el bucle de terminal conserva el historial devuelto por el
  grafo y lo pasa en la siguiente llamada a `invoke()`. Es una conversación en
  memoria durante la ejecución; al salir, no se guarda.

El modelo puede contestar preguntas generales directamente. Para probar la
ruta de herramienta, usa uno de los identificadores de demostración: `TP-1001` o
`TP-1002`. Si el identificador no existe, la herramienta informa que no lo
encontró.

## Requisitos y ejecución

El proyecto ya incluye `langgraph` y `langchain-openai` en
[`requirements.txt`](./requirements.txt). Activa `.venv`, define la clave de
OpenAI y ejecuta:

```bash
export OPENAI_API_KEY="tu-clave"
python 02_chatbot.py
```

En PowerShell:

```powershell
$env:OPENAI_API_KEY = "tu-clave"
python 02_chatbot.py
```

Opcionalmente, define `OPENAI_MODEL` para elegir otro modelo. Escribe `salir`
para terminar la conversación.
