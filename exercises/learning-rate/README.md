# Ejercicio: Efecto del learning rate

Compara cómo cambia el aprendizaje de una misma red (`784 → 128 → 64 → 10`) al usar tasas de aprendizaje distintas: por defecto `0.1`, `0.001` y `0.0001`.

## Qué controla el experimento

- Misma arquitectura, dataset MNIST, lotes de 64 y número de épocas.
- Reinicialización de pesos desde cero para cada valor.
- Semilla fija (`--seed 42`) para reproducir la inicialización y el orden de los lotes dentro de cada comparación.
- No guarda pesos ni sobrescribe los de la aplicación principal; solo registra métricas.

## Ejecución

Desde la raíz del repositorio (requiere las dependencias ya instaladas):

```bash
python exercises/learning-rate/compare_lr.py
```

Puedes probar otras tasas o reducir épocas mientras exploras:

```bash
python exercises/learning-rate/compare_lr.py --lrs 0.1 0.001 0.00001 --epochs 5
```

El script reutiliza MNIST en `data/` (lo descarga si hace falta) y usa CUDA si está disponible.

## Archivos generados

En `exercises/learning-rate/outputs/` (ignorada por Git):

- `results.csv` y `results.json`: pérdida media de entrenamiento y precisión real de test por época y por tasa.
- `train_loss.svg` y `test_accuracy.svg`: gráficas superpuestas para abrir en el navegador.

## Qué observar

- ¿La pérdida baja de forma estable o salta entre valores? ¿Con qué tasa ocurre?
- ¿Una curva que baja muy despacio podría mejorar con más épocas?
- ¿Por qué mirar la precisión de test durante la comparación sirve como referencia aquí, pero para seleccionar hiperparámetros rigurosamente conviene usar un conjunto de **validación** como en el ejercicio de sobreajuste?

Los porcentajes solo se conocen al ejecutar el experimento; este proyecto no incluye resultados inventados.
