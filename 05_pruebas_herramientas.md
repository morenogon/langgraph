# 05 - Pruebas de las rutas y del límite de herramientas

## Cómo ejecutar las pruebas

Desde la carpeta del proyecto y con `.venv` activado, ejecuta:

```bash
python -m unittest -v test_rutas_herramientas
```

Las pruebas usan `ModeloSimulado`, que devuelve mensajes preparados en vez de
conectarse a OpenAI. También usan una base SQLite temporal. No hace falta una
clave API, no se realizan llamadas de pago y no se crea una base de datos de
prueba en la carpeta del proyecto.

## Qué se comprueba

| Prueba | Qué demuestra |
| --- | --- |
| `test_respuesta_directa_no_llama_herramientas` | El asistente puede terminar sin usar una herramienta. |
| `test_consultar_ticket_invoca_la_herramienta_correcta` | El modelo puede solicitar `consultar_ticket` y usar su resultado. |
| `test_buscar_articulo_invoca_la_herramienta_correcta` | El modelo puede solicitar `buscar_articulo` y usar su resultado. |
| `test_identificadores_invalidos_o_inexistentes_tienen_respuesta_controlada` | Los formatos incorrectos y los IDs ausentes no provocan `KeyError`. |
| `test_argumento_de_tipo_incorrecto_vuelve_como_error_de_herramienta` | `ToolNode` devuelve al modelo un error de validación, en vez de ejecutar la función con el tipo incorrecto. |
| `test_fallo_de_herramienta_se_devuelve_al_asistente` | Un `ToolException` simulado vuelve como resultado de herramienta. |
| `test_fallo_simulado_del_modelo_se_propaga_sin_reintento` | Un error simulado del proveedor se informa y no se reintenta. |
| `test_no_supera_dos_llamadas_y_el_limite_se_reinicia_en_el_siguiente_turno` | Se ejecutan como máximo dos llamadas; una tercera se rechaza y el contador vuelve a cero en el siguiente turno. |
| `test_lote_de_mas_de_dos_llamadas_no_ejecuta_ninguna` | Una respuesta que pide tres herramientas juntas no supera el límite. |
| `test_memoria_tras_reinicio_y_conversaciones_separadas` | El historial continúa tras reabrir SQLite y los `thread_id` mantienen conversaciones separadas. |

El caso del límite verifica también que las llamadas simultáneas cuentan por
separado. Si el grupo solicitado supera las llamadas disponibles, se rechaza el
grupo entero; no se ejecuta parcialmente ni se invoca de nuevo al modelo para
decidir qué llamada descartar.

## Resultado de la ejecución

Validación ejecutada en el entorno `.venv` del proyecto:

```text
Ran 10 tests
OK
```

Las respuestas, los fallos del modelo y los fallos de la herramienta se
simularon localmente. Por tanto, el resultado confirma las rutas del grafo y el
aislamiento de SQLite sin depender de la disponibilidad del proveedor.

## Límite de seguridad

Las pruebas registran herramientas simuladas o las dos funciones de lectura
ficticias. Ninguna convierte una respuesta del modelo en código o comandos
ejecutables. El límite de dos cuenta las llamadas solicitadas por turno,
incluidas las simultáneas, las que tienen argumentos incorrectos y las que
fallan.
