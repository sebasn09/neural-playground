# Ejercicio: Validación, sobreajuste y early stopping

Este ejercicio entrena la red de Neural Playground separando el conjunto oficial de entrenamiento (60.000 imágenes) en dos partes reproducibles: por defecto **50.000 para train** y **10.000 para validación**.

## La regla de oro

- **Train:** los ejemplos con los que la red ajusta sus pesos mediante retropropagación.
- **Validación:** se usa después de cada época para medir generalización, elegir el mejor checkpoint y decidir cuándo parar (*early stopping*).
- **Test:** los 10.000 ejemplos oficiales permanecen intactos y **solo se evalúan una vez al final**, cargando los pesos de la mejor época de validación.

Si eligieras hiperparámetros mirando repetidamente el test, estarías filtrando información del test en tus decisiones.

## Ejecución

Desde la raíz del repositorio, con el entorno virtual y sus dependencias listos:

```bash
python exercises/validation-overfitting/train_val.py
```

Por defecto entrena como máximo 12 épocas con `lr=0.001` y paciencia de 3: si `val_loss` no mejora durante 3 épocas seguidas, detiene el entrenamiento antes de llegar a la época 12. Puedes desactivar el paro temprano para observar el sobreajuste completo:

```bash
python exercises/validation-overfitting/train_val.py --epochs 15 --patience 0
```

Otras opciones: `--lr`, `--batch-size`, `--val-size` y `--seed`.

## Archivos generados

En `exercises/validation-overfitting/outputs/` (ignorada por Git; los `*.pt` también lo están globalmente):

- `history.csv` y `summary.json`: pérdida y precisión por época, mejor época de validación y métricas finales de test.
- `loss_curves.svg` y `accuracy_curves.svg`: curvas superpuestas de entrenamiento (rojo) y validación (azul).
- `best_model.pt`: pesos correspondientes a la época con menor pérdida de validación.

## Qué observar

- La `train_loss` casi siempre continúa bajando porque la red se optimiza directamente sobre esos ejemplos. ¿En qué época la `val_loss` deja de bajar al mismo ritmo?
- ¿Las curvas de precisión divergen tanto como las de pérdida? Piensa en la diferencia entre perder poco en media y clasificar bien la etiqueta principal.
- Una red pequeña como esta puede sobreajustar poco en MNIST. Para provocar más sobreajuste puedes entrenar más épocas sin early stopping o combinar esto con un subconjunto pequeño de train (ideas para adaptar `--train-size` por tu cuenta).

Las métricas solo existen tras ejecutar localmente el script; no hay resultados precalculados ni pesos subidos al repositorio.
