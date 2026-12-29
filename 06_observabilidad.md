# 06 - Trazas y evaluación de prompts con datos sintéticos

El ejemplo reutiliza el grafo y las herramientas de solo lectura de
[`04_herramientas.py`](./04_herramientas.py). Una invocación del grafo se envía
una vez a cada plataforma mediante callbacks explícitos: no activa el tracing
global de LangSmith ni repite la llamada al modelo. Cada traza lleva
`query_id`, `conversation_id`, `execution_id`, modelo, variante y revisiones
exactas del prompt. LangGraph registra el grafo, sus nodos, llamadas al modelo,
herramientas y respuesta final.

## Preparación

1. Crea un proyecto **privado** en Langfuse y otro proyecto privado en
   LangSmith. Las claves de Langfuse ya están vinculadas al proyecto; en
   LangSmith, elige un workspace y configura el nombre del proyecto en las
   variables.
2. Copia `.env.example` a `.env` y completa las claves en el entorno, nunca en
   el código, JSONL, prompts o capturas. `.env` está excluido de Git. En una
   terminal Bash/Zsh, por ejemplo:

   ```bash
   set -a
   source .env
   set +a
   python -m pip install -r requirements.txt
   ```

   En PowerShell, carga los valores como variables de entorno antes de ejecutar
   los comandos. No es necesario instalar ni desplegar las plataformas.
3. `OPENAI_MODEL` elige el mismo modelo para ambas variantes; ambas usan
   temperatura `0` y streaming de uso de tokens. El valor por defecto es
   `gpt-4o-mini`.

Variables necesarias: `OPENAI_API_KEY`, `LANGFUSE_PUBLIC_KEY`,
`LANGFUSE_SECRET_KEY`, `LANGSMITH_API_KEY` y `LANGSMITH_PROJECT`. Define
`LANGFUSE_BASE_URL` para la región de Langfuse elegida y `LANGSMITH_ENDPOINT`
solo si usas un endpoint distinto al valor del ejemplo. No configures
`LANGSMITH_TRACING=true` ni `LANGCHAIN_TRACING_V2=true`: el script pasa un
tracer explícito para evitar duplicar ejecuciones.

## Desarrollar y fijar los prompts

Las plantillas `inicial` y `mejorado` están en el código. Antes de evaluarlas,
prueba los tres `EJEMPLOS_DESARROLLO` de `06_observabilidad.py` en los
playgrounds de ambos gestores: ticket existente, identificador ausente y
artículo inexistente. Ajusta la versión mejorada y repite esos ejemplos hasta
estar conforme. No uses las diez consultas de evaluación para afinar el prompt.

Cuando las dos plantillas estén listas, publícalas una sola vez:

```bash
python 06_observabilidad.py --publicar-prompts
```

El comando guarda las dos versiones en el mismo prompt de cada servicio. En
Langfuse conserva los números de versión; en LangSmith conserva los hashes de
commit. Las dos versiones son privadas y el archivo local ignorado
`prompt_versions.local.json` guarda las revisiones exactas. La evaluación las
recupera por esas revisiones, no por `latest` o una etiqueta mutable. No edites
las revisiones publicadas: cambia las plantillas, publícalas como nuevas
versiones y vuelve a fijar sus hashes antes de una evaluación nueva.

## Evaluación y diagnósticos

Ejecuta la evaluación:

```bash
python 06_observabilidad.py
```

Son diez preguntas sintéticas ejecutadas con las dos versiones, el mismo
modelo y los mismos parámetros (20 ejecuciones). Por defecto, después de cada
respuesta solicita un veredicto manual. Marca **acierto** solo si se cumplen
los tres criterios fijados antes de la prueba: responde a lo solicitado, usa la
herramienta cuando corresponde y no inventa resultados. Añade una nota si
marca fallo. `--sin-puntuacion-manual` deja el campo pendiente; no inventa una
puntuación. El juicio se guarda en el resultado local y se adjunta como score
booleano en Langfuse y feedback en LangSmith, relacionados con la traza por
`execution_id`.

Después se envía una traza de diagnóstico con `fallo_simulado` y otra con
`retraso_controlado` (1,5 segundos). En el fallo, `error_node` y la observación
de herramienta localizan `herramientas`; en la demora, compara la duración del
nodo `herramientas` con la latencia total para localizar el retraso. La llamada
al modelo posterior recibe el error como resultado de herramienta; el fallo no
se oculta ni se convierte en una respuesta inventada. Si el modelo no llama a
la herramienta de diagnóstico, el JSONL registra el error en `asistente` en
vez de presentar el caso como una prueba completada.

Cada ejecución añade una línea a `resultados_observabilidad.jsonl`, ignorado
por Git. Incluye identificadores, variante/revisiones, duración, herramientas,
errores y tokens disponibles. Los campos de tokens quedan `null` cuando el
proveedor no los devuelve; el resumen deja un total `null` si alguna ejecución
no informó ese campo. Al final se comparan aciertos manuales, latencia media,
llamadas de herramientas, errores y tokens de cada variante. No estima costes:
`cost_usd` queda `null` porque el precio depende del modelo y proveedor
configurados. Comprueba el consumo y el coste reportados en cada plataforma; si
falta, revisa el modelo y su tabla de precios en la configuración del proyecto
y usa datos de facturación reales. No introduzcas precios supuestos.

Para encontrar las trazas, abre el proyecto privado elegido en cada plataforma
y filtra por `query_id`, `execution_id`, `prompt_variant` o
`run_kind=fallo/retraso`. Copia desde la interfaz los enlaces de trazas y, si
se necesitan capturas de entrega, oculta cualquier identificador sensible
antes de compartirlas. Los enlaces dependen de las cuentas y proyectos del
usuario; este repositorio no incluye enlaces a proyectos ajenos.

## Protección y retención

- Langfuse usa el hook SDK `mask_otel_spans` para reemplazar direcciones de
  correo antes de exportar spans. LangSmith configura `Client.anonymizer` para
  transformar inputs y outputs antes de enviarlos. Ambos reemplazan también
  claves configuradas y patrones de tokens conocidos. El caso diez contiene
  `qa+synthetic@example.test`; ambos deben mostrar `[CORREO_OCULTO]` en vez de
  la dirección. El texto original solo se envía al modelo como dato ficticio;
  el archivo local de resultados también lo guarda enmascarado.
- No se incluyen claves, nombres reales, datos de usuario ni identificadores
  personales en metadata. `conversation_id` y `query_id` son etiquetas
  sintéticas, no mecanismos de autenticación.
- Conserva solo los identificadores técnicos, plantilla/revisión, modelo,
  tiempos, conteo de herramientas, errores sin secretos, tokens y evaluaciones
  necesarias para depurar. No conserves conversaciones crudas de producción.
- Para este ejercicio de desarrollo, elimina las trazas y el JSONL al terminar
  la evaluación (máximo recomendado: 30 días). En producción, define un plazo
  explícito con privacidad/seguridad; como punto de partida, 30 días y una
  extensión hasta 90 días solo si existe una necesidad documentada. Configura
  la retención correspondiente en cada servicio y aplica borrado a las
  exportaciones locales.

## Comparación práctica

En ambos productos se puede seguir el grafo desde la entrada hasta el resultado
final, inspeccionar herramientas y relacionar una respuesta con su revisión de
prompt. Langfuse facilita asociar observaciones, prompts y métricas en el mismo
proyecto y ofrece el masking en el SDK. LangSmith hace visibles las ejecuciones
de LangChain/LangGraph y permite comparar revisiones y proyectos de tracing;
su `anonymizer` transforma inputs y outputs antes de exportar. En los dos, la
estructura de spans y sus tiempos ayuda a atribuir el fallo o la demora al
nodo concreto, en vez de registrar únicamente una copia de la respuesta.
