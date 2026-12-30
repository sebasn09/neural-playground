import base64
import binascii
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image
from torchvision import transforms

from model import DigitClassifier, get_device

MODEL_PATH = Path(__file__).with_name("mnist_model.pt")

st.set_page_config(page_title="Neural Playground | sebasn09", page_icon="🧠", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background-color: #050505; color: #f5f5f5; }
    [data-testid="stHeader"] { background: rgba(5, 5, 5, 0.9); }
    h1, h2, h3 { color: #ffffff; }
    .accent { color: #ef233c; }
    .brand { color: #ef233c; font-weight: 700; letter-spacing: 0.08em; font-size: 0.85rem; }
    .result-card { background: #111111; border: 1px solid #3a0b10; border-radius: 14px; padding: 22px; text-align: center; }
    .digit { color: #ef233c; font-size: 5rem; font-weight: 800; line-height: 1; }
    .bar-row { display: flex; align-items: center; gap: 10px; margin: 8px 0; }
    .bar-label { width: 22px; font-weight: 700; }
    .bar-track { flex: 1; background: #1d1d1d; border-radius: 6px; height: 20px; overflow: hidden; }
    .bar-fill { background: #ef233c; height: 100%; }
    .bar-value { width: 58px; text-align: right; font-variant-numeric: tabular-nums; font-size: 0.85rem; }
    .stButton > button { background: #ef233c; color: white; border: none; border-radius: 8px; font-weight: 600; }
    .stButton > button:hover { background: #c9182b; color: white; border: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(model_path: str, modified_time: float):
    del modified_time  # Invalida la caché cuando cambian los pesos.
    device = get_device()
    model = DigitClassifier().to(device)
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, device


def preprocess_drawing(image: Image.Image) -> torch.Tensor | None:
    """Centra el trazo y lo convierte al formato 28x28 normalizado de MNIST."""
    gray = image.convert("L")
    array = np.asarray(gray)
    if array.size == 0 or int(array.max()) < 20 or int((array > 20).sum()) < 5:
        return None

    coords = np.argwhere(array > 20)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    cropped = gray.crop((int(x0), int(y0), int(x1), int(y1)))
    side = max(cropped.size) + 16
    square = Image.new("L", (side, side), 0)
    square.paste(cropped, ((side - cropped.width) // 2, (side - cropped.height) // 2))
    resized = square.resize((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(resized, (4, 4))
    tensor = transforms.ToTensor()(canvas)
    return transforms.Normalize((0.1307,), (0.3081,))(tensor)


st.markdown('<div class="brand">SEBASN09 · PORTAFOLIO ML</div>', unsafe_allow_html=True)
st.title("Neural Playground")
st.write("Dibuja un dígito del **0 al 9** y observa cómo una red neuronal entrenada con MNIST lo clasifica.")

if not MODEL_PATH.exists():
    st.error("Aún no se encontró `mnist_model.pt`. Ejecuta primero: `python train.py`")
    st.code("python -m pip install -r requirements.txt\npython train.py\nstreamlit run app.py")
    st.stop()

model, device = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
st.caption(f"Dispositivo activo: {device.type.upper()} · Arquitectura: 784 → 128 → 64 → 10")

initial_drawing = st.query_params.get("drawing", "")
left, right = st.columns([1, 1.25], gap="large")

with left:
    st.subheader("Lienzo de dibujo")
    encoded_initial = initial_drawing.replace("'", "")
    canvas_html = f"""
    <div style="font-family:sans-serif;background:#0b0b0b;padding:12px;border-radius:12px;border:1px solid #2b2b2b">
      <canvas id="pad" width="280" height="280" style="background:#000;touch-action:none;border:1px solid #ef233c;border-radius:8px;cursor:crosshair;display:block;margin:0 auto"></canvas>
      <button id="predict" style="width:100%;margin-top:10px;padding:10px;background:#ef233c;color:white;border:0;border-radius:7px;font-weight:bold;cursor:pointer">Predecir dibujo</button>
      <p style="color:#aaa;font-size:12px;text-align:center;margin:8px 0 0">Dibuja con el ratón o el dedo y pulsa «Predecir dibujo».</p>
    </div>
    <script>
    const c = document.getElementById('pad'), ctx = c.getContext('2d');
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, c.width, c.height);
    const initial = '{encoded_initial}';
    if (initial) {{ const img = new Image(); img.onload = () => ctx.drawImage(img, 0, 0, c.width, c.height); img.src = initial; }}
    let drawing = false;
    const pos = e => {{ const r = c.getBoundingClientRect(); return [((e.clientX-r.left)*c.width/r.width), ((e.clientY-r.top)*c.height/r.height)]; }};
    c.onpointerdown = e => {{ drawing = true; c.setPointerCapture(e.pointerId); const [x,y]=pos(e); ctx.beginPath(); ctx.moveTo(x,y); }};
    c.onpointermove = e => {{ if(!drawing) return; const [x,y]=pos(e); ctx.strokeStyle='#fff'; ctx.lineWidth=20; ctx.lineCap='round'; ctx.lineTo(x,y); ctx.stroke(); }};
    c.onpointerup = () => {{ drawing = false; }};
    document.getElementById('predict').onclick = () => {{
      const url = new URL(window.parent.location.href);
      url.searchParams.set('drawing', c.toDataURL('image/png'));
      window.parent.location.href = url.toString();
    }};
    </script>
    """
    components.html(canvas_html, height=380)

    if st.button("Limpiar lienzo", use_container_width=True):
        st.query_params.clear()
        st.rerun()

with right:
    st.subheader("Resultado de la red")
    if not initial_drawing.startswith("data:image/png;base64,"):
        st.info("El lienzo está vacío. Dibuja un número y pulsa **Predecir dibujo**.")
    else:
        try:
            raw = base64.b64decode(initial_drawing.split(",", 1)[1], validate=True)
            pil_image = Image.open(BytesIO(raw))
            tensor = preprocess_drawing(pil_image)
        except (binascii.Error, ValueError, OSError):
            tensor = None

        if tensor is None:
            st.warning("No se detectó un trazo válido. Dibuja un dígito con líneas visibles e inténtalo de nuevo.")
        else:
            with torch.no_grad():
                logits = model(tensor.unsqueeze(0).to(device))
                probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            prediction = int(probabilities.argmax())
            confidence = float(probabilities[prediction])
            st.markdown(
                f'<div class="result-card"><div style="color:#bbb">Dígito predicho</div>'
                f'<div class="digit">{prediction}</div>'
                f'<div>Confianza: <b>{confidence:.2%}</b></div></div>',
                unsafe_allow_html=True,
            )
            st.write("**Probabilidades por clase**")
            bars = "".join(
                f'<div class="bar-row"><span class="bar-label">{i}</span>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{p*100:.2f}%"></div></div>'
                f'<span class="bar-value">{p:.1%}</span></div>'
                for i, p in enumerate(probabilities)
            )
            st.markdown(bars, unsafe_allow_html=True)
            st.write("**Entrada preprocesada (28 × 28)**")
            st.image(((tensor.squeeze(0).numpy() * 0.3081 + 0.1307).clip(0, 1)), width=168)
