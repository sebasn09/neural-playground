# Ejercicio: Clasificación de prendas con Fashion-MNIST

Fashion-MNIST es un conjunto de **70.000 imágenes en escala de grises de 28 × 28** (60.000 de entrenamiento y 10.000 de prueba) con 10 categorías de ropa y accesorios. Está diseñado como sustituto directo de MNIST: cambian los datos, pero la forma de entrada y el número de salidas siguen siendo iguales.

Este ejercicio reutiliza `DigitClassifier` (`784 → 128 → 64 → 10`) desde `model.py` en la raíz, sin modificar la aplicación original ni añadir dependencias.

## Las 10 clases

| Índice | Prenda |
| --- | --- |
| 0 | Camiseta / top |
| 1 | Pantalón |
| 2 | Jersey |
| 3 | Vestido |
| 4 | Abrigo |
| 5 | Sandalia |
| 6 | Camisa |
| 7 | Zapatilla deportiva |
| 8 | Bolso |
| 9 | Botín |

## Qué cambia respecto a MNIST

1. **Etiquetas:** ya no son dígitos; `CrossEntropyLoss` sigue usando los índices enteros del 0 al 9.
2. **Normalización:** se usan la media (`0.2860`) y la desviación típica (`0.3530`) propias de Fashion-MNIST, tanto al entrenar como al predecir.
3. **Dificultad visual:** hay prendas con siluetas parecidas (por ejemplo, camiseta, camisa, jersey y abrigo). Es normal obtener menor precisión que en MNIST; solo se debe reportar la obtenida al ejecutar el script.

## Requisitos

Instala las dependencias del repositorio principal (`pip install -r requirements.txt`) y activa tu entorno virtual. La primera ejecución descargará Fashion-MNIST en la carpeta `data/` de la raíz (ignorada por Git).

## 1. Entrenar

Desde la raíz del repositorio:

```bash
python exercises/fashion-mnist/train.py
```

Por defecto realiza 5 épocas con Adam (`lr=0.001`), imprime la pérdida media y la precisión real en test tras cada época, y guarda los pesos en `exercises/fashion-mnist/fashion_model.pt` (ignorado por Git por ser un `*.pt`).

También puedes pasar argumentos:

```bash
python exercises/fashion-mnist/train.py --epochs 10 --batch-size 64 --lr 0.001
```

## 2. Clasificar una imagen

Con los pesos ya generados:

```bash
python exercises/fashion-mnist/predict.py ruta/a/prenda.png
```

El script convierte la imagen a escala de grises, la redimensiona a `28 × 28`, aplica la misma normalización del entrenamiento y muestra las **3 clases más probables** con sus porcentajes.

> Para mejores resultados con fotos propias, usa recortes centrados de una sola prenda, preferiblemente con fondo oscuro. Una foto doméstica con mucho fondo o varias prendas puede salirse de la distribución de Fashion-MNIST y producir predicciones confiadas pero incorrectas.

## Ideas para practicar

- Compara la precisión real de este modelo con la de tu modelo de dígitos usando el mismo número de épocas.
- Anota qué clases confunde más el modelo; después puedes combinar este script con el ejercicio de [matriz de confusión](../confusion-matrix/README.md) adaptando la carga del dataset.
- Observa qué ocurre con prendas de fondo claro y piensa en cómo **invertir la intensidad** afectaría a la entrada.

Los resultados numéricos se producen únicamente al ejecutar el entrenamiento local; este repositorio no incluye pesos ni métricas predefinidas.
