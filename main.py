import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile

app = FastAPI()

@app.get("/")
def home():
    return {"status": "ok", "message": "API OpenCV BGR to HSV activa"}

@app.post("/analizar-hsv")
async def analizar_hsv(
    file: UploadFile = File(...),
    h_min: int = 0,
    s_min: int = 120,
    v_min: int = 70,
    h_max: int = 10,
    s_max: int = 255,
    v_max: int = 255,
):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    imagen_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if imagen_bgr is None:
        return {"error": "No se pudo decodificar la imagen"}

    # Conversión de BGR a HSV
    imagen_hsv = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2HSV)

    lower_hsv = np.array([h_min, s_min, v_min])
    upper_hsv = np.array([h_max, s_max, v_max])

    mascara = cv2.inRange(imagen_hsv, lower_hsv, upper_hsv)
    pixeles_detectados = int(cv2.countNonZero(mascara))
    total_pixeles = int(mascara.size)
    porcentaje = round((pixeles_detectados / total_pixeles) * 100, 2) if total_pixeles else 0.0

    return {
        "alto": int(imagen_bgr.shape[0]),
        "ancho": int(imagen_bgr.shape[1]),
        "pixeles_detectados": pixeles_detectados,
        "porcentaje_area": porcentaje,
    }
