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

    imagen_hsv = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2HSV)

    lower_hsv = np.array([h_min, s_min, v_min], dtype=np.uint8)
    upper_hsv = np.array([h_max, s_max, v_max], dtype=np.uint8)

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


@app.post("/analizar-colores")
async def analizar_colores(file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    imagen_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if imagen_bgr is None:
        return {"error": "No se pudo decodificar la imagen"}

    # 1. Conversión única de BGR a HSV (en OpenCV: H en [0, 179], S y V en [0, 255])
    imagen_hsv = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2HSV)
    total_pixeles = int(imagen_hsv.shape[0] * imagen_hsv.shape[1])

    # 2. Definición de rangos HSV para los 8 colores solicitados
    # Nota: el rojo cruza el límite 0/179 en H, por eso se combinan dos rangos.
    rangos_hsv = {
        "rojo": [
            ([0, 80, 60], [10, 255, 255]),
            ([170, 80, 60], [179, 255, 255]),
        ],
        "naranja": [
            ([11, 90, 70], [21, 255, 255]),
        ],
        "amarillo": [
            ([22, 80, 70], [34, 255, 255]),
        ],
        "verde": [
            ([35, 60, 50], [85, 255, 255]),
        ],
        "azul": [
            ([90, 60, 50], [130, 255, 255]),
        ],
        "cafe_oscuro": [
            ([5, 60, 20], [20, 220, 110]),
        ],
        "negro": [
            ([0, 0, 0], [179, 255, 45]),
        ],
        "blanco": [
            ([0, 0, 190], [179, 55, 255]),
        ],
    }

    resultados = {}

    for nombre_color, rangos in rangos_hsv.items():
        mascara_color = np.zeros(imagen_hsv.shape[:2], dtype=np.uint8)
        for lower, upper in rangos:
            sub_mascara = cv2.inRange(
                imagen_hsv,
                np.array(lower, dtype=np.uint8),
                np.array(upper, dtype=np.uint8),
            )
            mascara_color = cv2.bitwise_or(mascara_color, sub_mascara)

        pixeles = int(cv2.countNonZero(mascara_color))
        porcentaje = round((pixeles / total_pixeles) * 100, 2) if total_pixeles else 0.0
        resultados[nombre_color] = {
            "pixeles_detectados": pixeles,
            "porcentaje_area": porcentaje,
        }

    return {
        "alto": int(imagen_bgr.shape[0]),
        "ancho": int(imagen_bgr.shape[1]),
        "total_pixeles": total_pixeles,
        "colores": resultados,
    }
