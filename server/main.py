from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from ultralytics import YOLO
import cv2
import numpy as np
import os
import asyncio
from datetime import datetime
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo import MongoClient
import yt_dlp
import threading
import time
from typing import Optional, Dict, Any, List
import base64
from PIL import Image
import io
import logging
from pydantic import BaseModel
import uvicorn
import queue
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv

# Cargar variables de entorno desde .env
load_dotenv()

# Configuración de logging mejorada
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('railytics.log')
    ]
)
logger = logging.getLogger(__name__)

# Configuración
MODEL_PATH = "railcar_reporting-mark.pt"  # Usar el modelo personalizado
YOUTUBE_URL = os.getenv("YOUTUBE_URL", "https://www.youtube.com/watch?v=23tmCNeFh7A")
MONGODB_URL = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
DATABASE_NAME = os.getenv("DATABASE_NAME", "Railytics_Model")
FRAMES_DETECTED_DIR = "frames_detections"
FRAMES_DISCARDED_DIR = "frames_discarted"

# Configuración de auto-inicio
AUTO_START_STREAM = os.getenv("AUTO_START_STREAM", "true").lower() == "true"
FRAME_INTERVAL = int(os.getenv("FRAME_INTERVAL", "30"))

# Clases específicas que queremos detectar (configuradas para tu modelo personalizado)
# Las clases detectadas en tu modelo railcar_reporting-mark.pt son:
TARGET_CLASSES = [
    "Locomotive",        # Locomotoras
    "Railcar",          # Vagones de tren
    "Reporting Mark"    # Marcas de reporte
]

# Threshold de confianza mínima para detecciones (incrementado para mejor calidad)
CONFIDENCE_THRESHOLD = 0.6

# Área mínima del bounding box para filtrar detecciones muy pequeñas
MIN_DETECTION_AREA = 1000  # píxeles cuadrados

# Crear directorios si no existen
os.makedirs(FRAMES_DETECTED_DIR, exist_ok=True)
os.makedirs(FRAMES_DISCARDED_DIR, exist_ok=True)

# Moved after lifespan definition

# Modelos Pydantic
class StreamConfig(BaseModel):
    youtube_url: str
    confidence_threshold: float = 0.5
    frame_interval: int = 30  # Analizar cada N frames

class DetectionResult(BaseModel):
    timestamp: datetime
    frame_path: str
    has_detections: bool
    detections: list
    confidence_scores: list

# Variables globales
model = None
mongodb_client = None
stream_active = False
stream_thread = None
mongodb_queue = queue.Queue()  # Cola para operaciones de MongoDB
executor = ThreadPoolExecutor(max_workers=2)  # Executor para operaciones async

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manejar el ciclo de vida de la aplicación"""
    global model, mongodb_client, stream_active, stream_thread

    # Startup
    try:
        # Cargar modelo YOLOv8
        if os.path.exists(MODEL_PATH):
            model = YOLO(MODEL_PATH)
            logger.info(f"Modelo YOLOv8 cargado exitosamente desde {MODEL_PATH}")
        else:
            # Si no existe el archivo, intentar descargar YOLOv8n
            logger.warning(f"Modelo no encontrado en {MODEL_PATH}, descargando YOLOv8n...")
            model = YOLO('yolov8n.pt')  # Esto descargará automáticamente el modelo
            logger.info("Modelo YOLOv8n descargado y cargado exitosamente")

        # Conexión a MongoDB
        mongodb_client = AsyncIOMotorClient(MONGODB_URL)
        await mongodb_client.admin.command('ping')
        logger.info("Conexión a MongoDB establecida")

        # Auto-iniciar stream si está configurado
        if AUTO_START_STREAM:
            logger.info("Iniciando captura automática de frames...")
            stream_active = True
            stream_thread = threading.Thread(
                target=stream_processor,
                args=(YOUTUBE_URL, FRAME_INTERVAL)
            )
            stream_thread.daemon = True
            stream_thread.start()
            logger.info("Captura automática iniciada")

    except Exception as e:
        logger.error(f"Error en startup: {e}")

    yield

    # Shutdown
    stream_active = False
    if mongodb_client:
        mongodb_client.close()
    logger.info("Sistema detenido")

app = FastAPI(title="Railcar Detection API", version="1.0.0", lifespan=lifespan)

def get_youtube_stream_url(youtube_url: str) -> str:
    """Obtener URL del stream directo de YouTube"""
    try:
        ydl_opts = {
            'format': 'best[height<=720]',  # Mejor calidad hasta 720p
            'noplaylist': True,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=False)
            stream_url = info['url']
            return stream_url
    except Exception as e:
        logger.error(f"Error obteniendo URL de stream: {e}")
        raise

def analyze_frame(frame: np.ndarray) -> tuple:
    """Analizar frame con el modelo YOLOv8"""
    global model

    if model is None:
        return False, [], []

    try:
        # Realizar predicción con YOLOv8
        results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)

        has_detections = False
        detections = []
        confidence_scores = []

        # Procesar resultados
        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    # Obtener información de la detección
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    confidence = float(box.conf[0])

                    # Verificar si la clase está en nuestras clases objetivo
                    if class_name in TARGET_CLASSES and confidence >= CONFIDENCE_THRESHOLD:
                        # Obtener coordenadas del bounding box (xyxy format)
                        x1, y1, x2, y2 = box.xyxy[0].tolist()

                        # Calcular área del bounding box para filtrar detecciones muy pequeñas
                        bbox_area = (x2 - x1) * (y2 - y1)

                        # Solo aceptar detecciones con área suficiente
                        if bbox_area >= MIN_DETECTION_AREA:
                            has_detections = True

                            detection_data = {
                                'class_id': class_id,
                                'class_name': class_name,
                                'confidence': confidence,
                                'bbox': {
                                    'x1': x1,
                                    'y1': y1,
                                    'x2': x2,
                                    'y2': y2,
                                    'width': x2 - x1,
                                    'height': y2 - y1,
                                    'area': bbox_area
                                }
                            }

                            detections.append(detection_data)
                            confidence_scores.append(confidence)

                            logger.info(f"Detectado: {class_name} con confianza {confidence:.2f} (área: {bbox_area:.0f}px²)")
                        else:
                            logger.debug(f"Detección descartada por área insuficiente: {class_name} con confianza {confidence:.2f} (área: {bbox_area:.0f}px²)")

        return has_detections, detections, confidence_scores

    except Exception as e:
        logger.error(f"Error analizando frame: {e}")
        return False, [], []

async def save_to_mongodb(detection_data: Dict[str, Any]):
    """Guardar resultado en MongoDB en la colección correspondiente"""
    global mongodb_client

    try:
        db = mongodb_client[DATABASE_NAME]
        # Usar colección específica según si hay detecciones
        collection_name = "detections" if detection_data.get("has_detections", False) else "frames_discarted"
        collection = db[collection_name]
        result = await collection.insert_one(detection_data)
        logger.debug(f"Guardado en MongoDB colección '{collection_name}' con ID: {result.inserted_id}")
    except Exception as e:
        logger.error(f"Error guardando en MongoDB: {e}")

def save_frame_with_detections(frame: np.ndarray, detections: list, timestamp: str) -> str:
    """Guardar frame con detecciones dibujadas y confidence scores"""
    try:
        # Crear una copia del frame para dibujar las detecciones
        frame_with_detections = frame.copy()

        # Dibujar las detecciones en el frame
        for detection in detections:
            bbox = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']

            # Coordenadas del bounding box
            x1, y1, x2, y2 = int(bbox['x1']), int(bbox['y1']), int(bbox['x2']), int(bbox['y2'])

            # Dibujar rectángulo de detección
            cv2.rectangle(frame_with_detections, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Preparar texto con clase y confidence
            label = f"{class_name}: {confidence:.2f}"

            # Calcular tamaño del texto para el fondo
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

            # Dibujar fondo del texto
            cv2.rectangle(frame_with_detections,
                         (x1, y1 - text_height - 10),
                         (x1 + text_width, y1),
                         (0, 255, 0), -1)

            # Dibujar texto
            cv2.putText(frame_with_detections, label,
                       (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                       (0, 0, 0), 2)

        # Guardar frame solo en frames_detections
        filename = f"detection_{timestamp}.jpg"
        filepath = os.path.join(FRAMES_DETECTED_DIR, filename)

        # Guardar imagen
        success = cv2.imwrite(filepath, frame_with_detections)

        if success:
            logger.debug(f"Frame con detecciones guardado: {filepath}")
            return filepath
        else:
            logger.error(f"Error al guardar frame con detecciones en {filepath}")
            return ""

    except Exception as e:
        logger.error(f"Error guardando frame con detecciones: {e}")
        return ""

def save_frame_without_detections(frame: np.ndarray, timestamp: str) -> str:
    """Guardar frame sin detecciones"""
    try:
        # Guardar frame original sin modificaciones en frames_discarted
        filename = f"frame_{timestamp}.jpg"
        filepath = os.path.join(FRAMES_DISCARDED_DIR, filename)

        # Guardar imagen
        success = cv2.imwrite(filepath, frame)

        if success:
            logger.debug(f"Frame sin detecciones guardado: {filepath}")
            return filepath
        else:
            logger.error(f"Error al guardar frame sin detecciones en {filepath}")
            return ""

    except Exception as e:
        logger.error(f"Error guardando frame sin detecciones: {e}")
        return ""

def mongodb_worker():
    """Worker thread para procesar operaciones de MongoDB"""
    global mongodb_client, stream_active

    def save_to_mongodb_sync(detection_data):
        """Versión síncrona de save_to_mongodb"""
        try:
            # Usar cliente síncrono de MongoDB
            sync_client = MongoClient(MONGODB_URL)
            db = sync_client[DATABASE_NAME]
            # Usar colección específica según si hay detecciones
            collection_name = "detections" if detection_data.get("has_detections", False) else "frames_discarted"
            collection = db[collection_name]
            result = collection.insert_one(detection_data)
            logger.debug(f"Guardado en MongoDB colección '{collection_name}' con ID: {result.inserted_id}")
            sync_client.close()
        except Exception as e:
            logger.error(f"Error guardando en MongoDB: {e}")

    while stream_active:
        try:
            # Obtener datos de la cola con timeout
            detection_data = mongodb_queue.get(timeout=1.0)
            save_to_mongodb_sync(detection_data)
            mongodb_queue.task_done()
        except queue.Empty:
            continue
        except Exception as e:
            logger.error(f"Error en mongodb_worker: {e}")

def stream_processor(youtube_url: str, frame_interval: int = 30):
    """Procesar stream de YouTube en hilo separado"""
    global stream_active

    retry_count = 0
    max_retries = 50  # Aumentar intentos para mejor persistencia

    logger.info(f"=== INICIANDO SISTEMA DE CAPTURA CONTINUA ===")
    logger.info(f"URL: {youtube_url}")
    logger.info(f"Intervalo de frames: {frame_interval}")
    logger.info(f"Directorio detecciones: {FRAMES_DETECTED_DIR}")
    logger.info(f"Directorio descartados: {FRAMES_DISCARDED_DIR}")

    while stream_active and retry_count < max_retries:
        try:
            logger.info(f"Iniciando procesamiento de stream (intento {retry_count + 1}): {youtube_url}")

            # Obtener URL del stream
            stream_url = get_youtube_stream_url(youtube_url)
            logger.info(f"URL de stream obtenida: {stream_url[:100]}...")

            # Abrir captura de video con configuración mejorada
            cap = cv2.VideoCapture(stream_url)

            if not cap.isOpened():
                logger.error("No se pudo abrir la captura de video")
                retry_count += 1
                time.sleep(5)
                continue

            # Configurar captura para mejor rendimiento
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reducir buffer para menor latencia
            cap.set(cv2.CAP_PROP_FPS, 30)  # Intentar mantener 30 FPS
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # Ancho de frame
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)  # Alto de frame

            # Verificar que la captura está funcionando
            ret, test_frame = cap.read()
            if not ret or test_frame is None:
                logger.error("No se pudo leer frame de prueba")
                cap.release()
                retry_count += 1
                time.sleep(5)
                continue

            logger.info(f"Captura de video iniciada correctamente. Tamaño de frame: {test_frame.shape}")

            # Iniciar worker de MongoDB
            mongodb_thread = threading.Thread(target=mongodb_worker)
            mongodb_thread.daemon = True
            mongodb_thread.start()

            frame_count = 0
            consecutive_failures = 0
            max_consecutive_failures = 10

            while stream_active and cap.isOpened():
                ret, frame = cap.read()

                if not ret or frame is None:
                    consecutive_failures += 1
                    logger.warning(f"No se pudo leer frame (fallos consecutivos: {consecutive_failures})")

                    if consecutive_failures >= max_consecutive_failures:
                        logger.error("Demasiados fallos consecutivos, reiniciando captura...")
                        break

                    time.sleep(0.5)
                    continue

                # Resetear contador de fallos
                consecutive_failures = 0

                # Verificar que el frame es válido
                if frame.size == 0:
                    logger.warning("Frame vacío recibido")
                    continue


                # Procesar solo cada N frames
                if frame_count % frame_interval == 0:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

                    # Analizar frame
                    has_detections, detections, confidence_scores = analyze_frame(frame)

                    frame_path = ""

                    # Guardar TODOS los frames (con y sin detecciones)
                    if has_detections and len(detections) > 0:
                        # Frame CON detecciones - guardar en frames_detections
                        frame_path = save_frame_with_detections(frame, detections, timestamp)

                        if frame_path:
                            # Preparar datos para MongoDB (frames con detecciones)
                            detection_data = {
                                "timestamp": datetime.now(),
                                "frame_path": frame_path,
                                "has_detections": has_detections,
                                "detections": detections,
                                "confidence_scores": confidence_scores,
                                "frame_number": frame_count,
                                "frame_size": frame.shape
                            }

                            # Agregar a la cola para MongoDB
                            mongodb_queue.put(detection_data)

                            # Log solo cuando hay detecciones (información importante)
                            detection_summary = ", ".join([f"{det['class_name']}({det['confidence']:.2f})" for det in detections])
                            logger.info(f"DETECCIÓN Frame {frame_count}: {len(detections)} objetos - {detection_summary}")
                        else:
                            logger.error(f"Error al guardar frame {frame_count} con detecciones")
                    else:
                        # Frame SIN detecciones - guardar en frames_discarted
                        frame_path = save_frame_without_detections(frame, timestamp)

                        if frame_path:
                            # Preparar datos para MongoDB (frames sin detecciones)
                            detection_data = {
                                "timestamp": datetime.now(),
                                "frame_path": frame_path,
                                "has_detections": False,
                                "detections": [],
                                "confidence_scores": [],
                                "frame_number": frame_count,
                                "frame_size": frame.shape
                            }

                            # Agregar a la cola para MongoDB
                            mongodb_queue.put(detection_data)

                            logger.debug(f"Frame {frame_count} sin detecciones guardado")
                        else:
                            logger.error(f"Error al guardar frame {frame_count} sin detecciones")

                            # Si falla el guardado físico, al menos guardar en MongoDB sin ruta
                            detection_data = {
                                "timestamp": datetime.now(),
                                "frame_path": "",
                                "has_detections": False,
                                "detections": [],
                                "confidence_scores": [],
                                "frame_number": frame_count,
                                "frame_size": frame.shape
                            }
                            mongodb_queue.put(detection_data)

                frame_count += 1

                # Log periódico de estado cada 100 frames procesados (no cada frame)
                if frame_count % 100 == 0:
                    logger.info(f"=== ESTADO: {frame_count} frames procesados ===")

            cap.release()

            if stream_active:
                logger.warning("Captura terminó inesperadamente, reintentando...")
                retry_count += 1
                time.sleep(5)
            else:
                logger.info("Stream procesado completado por solicitud del usuario")
                break

        except Exception as e:
            logger.error(f"Error procesando stream: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            retry_count += 1
            if retry_count < max_retries:
                logger.info(f"Reintentando en 10 segundos... (intento {retry_count + 1}/{max_retries})")
                time.sleep(10)

    if retry_count >= max_retries:
        logger.error("Se agotaron los intentos de reconexión")

    stream_active = False
    logger.info("Stream processor finalizado")

@app.post("/start-stream")
async def start_stream(config: StreamConfig):
    """Iniciar procesamiento del stream de YouTube"""
    global stream_active, stream_thread
    
    if stream_active:
        raise HTTPException(status_code=400, detail="Stream ya está activo")
    
    if not config.youtube_url:
        raise HTTPException(status_code=400, detail="URL de YouTube requerida")
    
    try:
        stream_active = True
        stream_thread = threading.Thread(
            target=stream_processor,
            args=(config.youtube_url, config.frame_interval)
        )
        stream_thread.daemon = True
        stream_thread.start()
        
        return {"message": "Stream iniciado exitosamente", "url": config.youtube_url}
        
    except Exception as e:
        stream_active = False
        raise HTTPException(status_code=500, detail=f"Error iniciando stream: {str(e)}")

@app.post("/stop-stream")
async def stop_stream():
    """Detener procesamiento del stream"""
    global stream_active
    
    if not stream_active:
        raise HTTPException(status_code=400, detail="No hay stream activo")
    
    stream_active = False
    return {"message": "Stream detenido exitosamente"}

@app.get("/stream-status")
async def get_stream_status():
    """Obtener estado actual del stream"""
    return {
        "active": stream_active,
        "model_loaded": model is not None,
        "mongodb_connected": mongodb_client is not None
    }

@app.get("/detections")
async def get_detections(limit: int = 50, has_detections: Optional[bool] = None):
    """Obtener historial de detecciones y frames descartados"""
    global mongodb_client

    try:
        db = mongodb_client[DATABASE_NAME]

        results = []

        if has_detections is None:
            # Obtener de ambas colecciones
            detections_collection = db.detections
            frames_discarted_collection = db.frames_discarted

            # Obtener detecciones
            cursor_detections = detections_collection.find({}).sort("timestamp", -1).limit(limit//2)
            detections = await cursor_detections.to_list(length=limit//2)

            # Obtener frames descartados
            cursor_frames = frames_discarted_collection.find({}).sort("timestamp", -1).limit(limit//2)
            frames_discarted = await cursor_frames.to_list(length=limit//2)

            results = detections + frames_discarted
        elif has_detections:
            # Solo detecciones
            collection = db.detections
            cursor = collection.find({}).sort("timestamp", -1).limit(limit)
            results = await cursor.to_list(length=limit)
        else:
            # Solo frames descartados
            collection = db.frames_discarted
            cursor = collection.find({}).sort("timestamp", -1).limit(limit)
            results = await cursor.to_list(length=limit)

        # Convertir ObjectId a string para JSON
        for result in results:
            result["_id"] = str(result["_id"])

        # Ordenar por timestamp si se combinaron ambas colecciones
        if has_detections is None and results:
            results = sorted(results, key=lambda x: x["timestamp"], reverse=True)[:limit]

        return {"detections": results, "total": len(results)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error obteniendo detecciones: {str(e)}")

@app.get("/statistics")
async def get_statistics():
    """Obtener estadísticas de detecciones"""
    global mongodb_client

    try:
        db = mongodb_client[DATABASE_NAME]
        detections_collection = db.detections
        frames_discarted_collection = db.frames_discarted

        # Contar documentos en ambas colecciones
        frames_with_detections = await detections_collection.count_documents({})
        frames_without_detections = await frames_discarted_collection.count_documents({})
        total_frames = frames_with_detections + frames_without_detections

        return {
            "total_frames": total_frames,
            "frames_with_detections": frames_with_detections,
            "frames_without_detections": frames_without_detections,
            "detection_rate": (frames_with_detections / total_frames * 100) if total_frames > 0 else 0
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error obteniendo estadísticas: {str(e)}")

@app.get("/model-info")
async def get_model_info():
    """Obtener información del modelo cargado"""
    global model

    if model is None:
        raise HTTPException(status_code=500, detail="Modelo no cargado")

    try:
        model_classes = list(model.names.values()) if hasattr(model, 'names') else []
        return {
            "model_path": MODEL_PATH,
            "model_classes": model_classes,
            "target_classes": TARGET_CLASSES,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "total_classes": len(model_classes)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error obteniendo información del modelo: {str(e)}")

@app.get("/health")
async def health_check():
    """Verificar salud de la API"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "mongodb_connected": mongodb_client is not None,
        "stream_active": stream_active,
        "auto_start_enabled": AUTO_START_STREAM,
        "directories_exist": {
            "frames_detections": os.path.exists(FRAMES_DETECTED_DIR),
            "frames_discarded": os.path.exists(FRAMES_DISCARDED_DIR)
        }
    }

@app.get("/force-start")
async def force_start():
    """Forzar inicio manual del sistema si el auto-inicio falló"""
    global stream_active, stream_thread

    if stream_active:
        return {"message": "Sistema ya está activo", "status": "running"}

    try:
        stream_active = True
        stream_thread = threading.Thread(
            target=stream_processor,
            args=(YOUTUBE_URL, FRAME_INTERVAL)
        )
        stream_thread.daemon = True
        stream_thread.start()
        logger.info("Sistema iniciado manualmente")
        return {"message": "Sistema iniciado manualmente", "status": "started"}
    except Exception as e:
        stream_active = False
        logger.error(f"Error iniciando sistema manualmente: {e}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

if __name__ == "__main__":
    logger.info("=== INICIANDO SERVIDOR RAILYTICS ===")
    logger.info(f"AUTO_START_STREAM: {AUTO_START_STREAM}")
    logger.info(f"YOUTUBE_URL: {YOUTUBE_URL}")
    logger.info(f"FRAME_INTERVAL: {FRAME_INTERVAL}")
    logger.info(f"MODEL_PATH: {MODEL_PATH}")
    logger.info("=======================================")
    uvicorn.run(app, host="127.0.0.1", port=8001)