# Neural Playground

> **Nota:** este proyecto es experimental y aún no se ha probado localmente.

Proyecto educativo de **sebasn09** para el portafolio personal en GitHub. Reconoce dígitos manuscritos del 0 al 9 con una red neuronal totalmente conectada entrenada con MNIST.

## Arquitectura

`784 → 128 (ReLU) → 64 (ReLU) → 10`

- Usa **CUDA** automáticamente si PyTorch la detecta; de lo contrario, usa **CPU**.
- El lienzo convierte el trazo a una imagen centrada de `28 × 28` con la misma normalización de MNIST.
- La interfaz está en español y muestra dígito predicho, confianza, probabilidades y entrada preprocesada.

## Instalación en Windows 11

Requisitos: Python 3.12 y PowerShell.

```powershell
cd neural-playground
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell bloquea la activación, ejecuta una vez:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

## Entrenamiento

```powershell
python train.py
```

Por defecto entrena 5 épocas, descarga MNIST en `data/`, imprime la pérdida y precisión reales de prueba, y guarda los pesos en `mnist_model.pt`.

Opciones útiles:

```powershell
python train.py --epochs 5 --batch-size 64 --lr 0.001
```

## Ejecución de la aplicación

Después de entrenar:

```powershell
streamlit run app.py
```

Se abrirá en el navegador (normalmente en `http://localhost:8501`). Dibuja un número, pulsa **Predecir dibujo** y usa **Limpiar lienzo** para borrarlo.

## Estructura

- `app.py`: interfaz Streamlit, lienzo HTML5, preprocesamiento e inferencia.
- `model.py`: definición de la red y selección CPU/CUDA.
- `train.py`: descarga MNIST, entrena, evalúa y guarda pesos.
- `requirements.txt`: dependencias mínimas.

## Subir a GitHub

Sube el código a un repositorio de `sebasn09`. Puedes añadir `data/`, `.venv/` y `__pycache__/` a `.gitignore`; conserva `mnist_model.pt` solo si deseas distribuir los pesos entrenados (GitHub recomienda archivos pequeños; este pesa menos de 1 MB).
