# Ejercicio: Matriz de confusión (MNIST)

Este ejercicio analiza los errores de una red ya entrenada **sin volver a entrenarla**. Usa la misma arquitectura, normalización y clases de Neural Playground, por lo que no añade dependencias fuera de `requirements.txt`.

## Qué practicarás

- La diferencia entre **accuracy global** y el comportamiento por cada dígito.
- Cómo leer una matriz de confusión: **filas = clase real** y **columnas = clase predicha**.
- Por qué la diagonal contiene aciertos y las demás celdas revelan pares confundidos (por ejemplo, `real 4 -> predicho 9`).
- Por qué un mismo porcentaje de precisión puede ocultar dígitos que se reconocen peor que otros (recall por clase).

## Requisitos previos

1. Haber instalado las dependencias del proyecto principal.
2. Tener pesos entrenados en `mnist_model.pt` (raíz del repositorio). Si aún no existen:

   ```bash
   python train.py
   ```

## Ejecución

Desde la raíz del repositorio:

```bash
python exercises/confusion-matrix/evaluate.py
```

O indicando una ruta distinta de pesos:

```bash
python exercises/confusion-matrix/evaluate.py --weights ruta/al/modelo.pt
```

La primera vez, `torchvision` descargará el conjunto de prueba de MNIST (10.000 imágenes) en `data/` si aún no está descargado. La evaluación usa CUDA automáticamente cuando está disponible y CPU en caso contrario.

## Resultados que genera

Se guardan en `exercises/confusion-matrix/outputs/` (ignorada por Git):

- `confusion_matrix.csv`: tabla de conteos para abrirla en Excel o analizarla con pandas.
- `confusion_matrix.svg`: mapa de calor de la matriz; se abre directamente en el navegador.
- `summary.json`: precisión global calculada sobre test, recall por dígito y los 10 pares de confusión más frecuentes.

Estos números proceden únicamente de la ejecución local sobre los 10.000 ejemplos de test. No están incluidos en el repositorio porque los pesos aún no se han entrenado en este entorno.

## Preguntas para tu práctica

1. ¿Qué dos dígitos se confunden con más frecuencia? Observa visualmente imágenes de ambos.
2. ¿Coincide el dígito con menor recall con el que tiene menos aciertos en la diagonal?
3. Si duplicas la importancia de un dígito en una aplicación real, ¿te bastaría con mirar la accuracy global?
