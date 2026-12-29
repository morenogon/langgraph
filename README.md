# LangGraph desde cero

Ejemplos progresivos para aprender a crear grafos con Python y LangGraph: desde
un flujo sencillo hasta un chatbot con herramientas y memoria persistente.

## Ejemplos

| Archivo | Qué se practica |
| --- | --- |
| [`main.py`](./main.py) | Grafo básico con dos nodos que limpia texto y prepara un saludo, sin modelo. |
| [`01_grafo.py`](./01_grafo.py) | Estado de LangGraph y elección entre una respuesta fija y un modelo de OpenAI. |
| [`02_chatbot.py`](./02_chatbot.py) | Chat de varios turnos con un modelo y una herramienta de consulta de pedidos ficticios. |
| [`03_memoria.py`](./03_memoria.py) | Checkpointer `SqliteSaver` para guardar y reanudar conversaciones usando `thread_id`. |
| [`04_herramientas.py`](./04_herramientas.py) | Memoria y dos herramientas de solo lectura, con un máximo de dos llamadas por turno. |
| [`06_observabilidad.py`](./06_observabilidad.py) | Comparación de prompts fijados, conjunto sintético y trazas en Langfuse y LangSmith. |

Cada ejemplo tiene una guía con explicación y diagrama:
[`01_grafo.md`](./01_grafo.md), [`02_chatbot.md`](./02_chatbot.md),
[`03_memoria.md`](./03_memoria.md) y [`04_herramientas.md`](./04_herramientas.md).
Los casos simulados y sus resultados están en
[`05_pruebas_herramientas.md`](./05_pruebas_herramientas.md).
La configuración, evaluación y protección de datos de observabilidad se
explican en [`06_observabilidad.md`](./06_observabilidad.md).

## Requisitos

- Python 3.10 o posterior
- Visual Studio Code con la extensión Python
- Una clave de OpenAI para los ejemplos que usan un modelo (`01_grafo.py` en
  modo `modelo`, y `02_chatbot.py`, `03_memoria.py` y `04_herramientas.py`)

## Preparar el entorno

Abre esta carpeta en VS Code y selecciona `.venv` con **Python: Select
Interpreter**. Si todavía no existe el entorno, créalo e instala las
dependencias:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

En PowerShell, activa el entorno con `.venv\Scripts\Activate.ps1`.

## Ejecutar los ejemplos

### Grafo básico, sin modelo

```bash
python main.py
python main.py "  LangGraph   desde VS Code "
```

### Estado y primera llamada al modelo

El modo fijo no necesita clave:

```bash
python 01_grafo.py
python 01_grafo.py --modo fijo "Necesito ayuda con mi cuenta"
```

Para probar el modelo, define `OPENAI_API_KEY`:

```bash
export OPENAI_API_KEY="tu-clave"
python 01_grafo.py --modo modelo "Necesito ayuda con mi cuenta"
```

### Chatbot con herramientas

```bash
python 02_chatbot.py
```

Escribe `salir` para terminar. Esta versión conserva el historial solo mientras
el programa está abierto.

### Chatbot con memoria persistente

```bash
python 03_memoria.py
python 03_memoria.py --thread-id "id-mostrado-al-iniciar"
```

Se guarda el historial en `conversaciones.sqlite`. Reutiliza el mismo
`thread_id` para continuar una conversación; omite la opción para iniciar otra.

### Chatbot con dos herramientas

```bash
python 04_herramientas.py
python 04_herramientas.py --thread-id "id-mostrado-al-iniciar"
```

La consulta de tickets y la búsqueda de artículos leen datos ficticios en
diccionarios de Python. El estado se guarda en
`conversaciones_herramientas.sqlite`.

### Pruebas simuladas

Las pruebas no necesitan una clave de OpenAI ni hacen llamadas de pago:

```bash
python -m unittest -v test_rutas_herramientas
```

Para ejecutar también las pruebas de observabilidad, usa:

```bash
python -m unittest -v test_rutas_herramientas test_observabilidad
```

En PowerShell, configura la clave antes de ejecutar un ejemplo con modelo:

```powershell
$env:OPENAI_API_KEY = "tu-clave"
```

Opcionalmente, define `OPENAI_MODEL` para elegir otro modelo. El valor
predeterminado es `gpt-4o-mini`.

### Evaluación y trazas en Langfuse y LangSmith

Sigue [`06_observabilidad.md`](./06_observabilidad.md) para configurar las
variables de entorno, publicar y fijar las dos versiones de prompt, y ejecutar
la comparación sintética. El script no instala ni despliega ninguna plataforma.

## Seguridad

- No incluyas `OPENAI_API_KEY` en el código ni en el repositorio.
- Los `thread_id` separan conversaciones, pero **no autentican usuarios** ni
  conceden permisos. Una aplicación real debe comprobar la identidad y el acceso
  en el servidor.
- Los archivos SQLite contienen historial de conversaciones: mantenlos
  privados.
- `04_herramientas.py` solo ejecuta las dos funciones de lectura registradas;
  no ejecuta código ni comandos generados por el modelo.
