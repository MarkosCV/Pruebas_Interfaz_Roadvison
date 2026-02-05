'''
-----------------------------------------------------------------------------------------------------------------------------------------------
------------------------------------------------ RoadVision - Backend para RF-DETR -------------------------------------------------------------
-------------------------------------------------------- Grupo de investigación Gepar ---------------------------------------------------------
----------------------------------------------------------- Universidad de Antioquia ----------------------------------------------------------
------------------------------------------------------------- Medellín, Colombia --------------------------------------------------------------
---------------------------------------------------------------- Febrero, 2026 -----------------------------------------------------------------
-----------------------------------------------------------------------------------------------------------------------------------------------
'''

import os
import pandas as pd
import cv2
import numpy as np
import torch
from datetime import datetime
from skimage import img_as_float
from scipy.ndimage import gaussian_filter
from rfdetr import RFDETRSmall
from PIL import Image


# --- Funciones de preprocesado ---
def imflatfield(image, sigma=40):
    '''Corrección de campo plano para mejorar uniformidad de iluminación.'''
    if image.dtype != np.float32:
        image = img_as_float(image)
    corrected = np.zeros_like(image)
    for c in range(3):
        fondo = gaussian_filter(image[:, :, c], sigma=sigma)
        corrected[:, :, c] = np.clip((image[:, :, c] - fondo) + np.mean(fondo), 0, 1)
    return (corrected * 255).astype(np.uint8)


def preprocesar_pavimento(frame, metodo='completo'):
    '''Pipeline de preprocesamiento específico para detección de huecos.'''
    if metodo == 'simple':
        return imflatfield(frame, sigma=50)
    elif metodo == 'clahe':
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_clahe = clahe.apply(gray)
        return cv2.cvtColor(gray_clahe, cv2.COLOR_GRAY2BGR)
    elif metodo == 'bilateral':
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_clahe = clahe.apply(gray)
        bilateral = cv2.bilateralFilter(gray_clahe, 9, 75, 75)
        return cv2.cvtColor(bilateral, cv2.COLOR_GRAY2BGR)
    else:  # 'completo'
        frame_corregido = imflatfield(frame, sigma=50)
        gray = cv2.cvtColor(frame_corregido, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_clahe = clahe.apply(gray)
        bilateral = cv2.bilateralFilter(gray_clahe, 9, 75, 75)
        frame_procesado = cv2.cvtColor(bilateral, cv2.COLOR_GRAY2BGR)
        return frame_procesado


class RoadVisionProcessor:
    '''Procesador para RF-DETR - Solo Imágenes'''
    
    def __init__(self, model_path=r"D:\MarcosCV\pruebas_interfaz\best_ema.pth", 
                 num_classes=1,
                 metodo_preprocesamiento='completo'):
        '''
        Constructor de RoadVisionProcessor para RF-DETR.
        
        Parámetros:
            model_path (str): Ruta al archivo checkpoint_best_ema.pth
            num_classes (int): Número de clases (por defecto 1 para huecos)
            metodo_preprocesamiento (str): Método de preprocesamiento
        '''
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"No se encontró el modelo en: {model_path}")
        
        print(f"Cargando modelo RF-DETR desde: {model_path}")
        
        try:
            # Crear modelo RF-DETR Small
            self.model = RFDETRSmall(num_classes=num_classes)
            
            # Cargar checkpoint
            state = torch.load(model_path, map_location="cpu")
            
            # Extraer pesos EMA
            if "ema" in state:
                state = state["ema"]
                print("   Usando pesos EMA")
            elif "model" in state:
                state = state["model"]
                print("   Usando pesos del modelo")
            
            # Cargar pesos en el modelo
            try:
                torch_model = self.model.model.model
            except AttributeError:
                torch_model = self.model.model
            
            torch_model.load_state_dict(state, strict=False)
            
            # Optimizar para inferencia
            self.model.optimize_for_inference(compile=False)
            self.model.names = ["hueco"]
            
            print(f"Modelo RF-DETR cargado exitosamente")
            
        except Exception as e:
            raise Exception(f"Error al cargar el modelo: {e}")
        
        self.resultados_inferencia = []
        self.metodo_preprocesamiento = metodo_preprocesamiento
        self.total_huecos_acumulado = 0
        self.imagenes_procesadas = 0
        
        # Configuración de salida
        self.carpeta_resultados = os.path.join(os.getcwd(), "resultados_roadvision")
        os.makedirs(self.carpeta_resultados, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.ruta_excel = os.path.join(self.carpeta_resultados, f"detecciones_huecos_{timestamp}.xlsx")
    
    
    def inferir_rfdetr(self, frame, conf_threshold=0.25):
        """
        Realiza inferencia con RF-DETR.
        
        Parámetros:
            frame (np.ndarray): Frame BGR de OpenCV.
            conf_threshold (float): Umbral de confianza.
        
        Retorna:
            list: Lista de detecciones con formato [x1, y1, x2, y2, conf]
        """
        try:
            # Convertir BGR (OpenCV) a RGB (PIL)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # Predicción con RF-DETR
            detections = self.model.predict(pil_image, conf_threshold=conf_threshold)
            
            # Convertir a formato compatible
            detecciones_lista = []
            
            if detections is not None and len(detections.xyxy) > 0:
                for i in range(len(detections.xyxy)):
                    bbox = detections.xyxy[i]
                    conf = detections.confidence[i]
                    
                    detecciones_lista.append({
                        'bbox': bbox.tolist() if hasattr(bbox, 'tolist') else list(bbox),
                        'conf': float(conf),
                        'class': 'hueco'
                    })
            
            return detecciones_lista
            
        except Exception as e:
            print(f"Error en inferencia: {e}")
            return []
    
    
    def dibujar_detecciones(self, frame, detecciones):
        """
        Dibuja detecciones con colores según confianza.
        Escala: grises -> amarillos -> blancos
        """
        if not detecciones:
            return frame
        
        for det in detecciones:
            bbox = det['bbox']
            
            if len(bbox) == 4:
                x1, y1, x2, y2 = map(int, bbox)
            else:
                continue
            
            # Validar coordenadas
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            
            conf = det['conf']
            
            # Colores según confianza: gris -> amarillo -> blanco
            if conf < 0.5:
                color = (100, 100, 100)  # Gris
                grosor = 2
            elif conf < 0.7:
                color = (0, 200, 255)    # Amarillo
                grosor = 3
            else:
                color = (255, 255, 255)  # Blanco
                grosor = 3
            
            # Dibujar rectángulo
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, grosor)
            
            # Etiqueta con fondo
            label = f'Hueco {conf:.2f}'
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w + 5, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (0, 0, 0), 2)
        
        return frame
    
    
    def procesar_imagen(self, imagen_path, output_path, callback=None):
        """
        Procesa una imagen y acumula resultados.
        
        Retorna:
            tuple: (imagen_resultado, cantidad_huecos, confianza_promedio)
        """
        print(f"Procesando imagen: {os.path.basename(imagen_path)}")
        
        imagen = cv2.imread(imagen_path)
        if imagen is None:
            raise ValueError(f"No se pudo cargar la imagen: {imagen_path}")
        
        print(f"Resolución: {imagen.shape[1]}x{imagen.shape[0]}")
        
        # Preprocesar
        imagen_proc = preprocesar_pavimento(imagen, metodo=self.metodo_preprocesamiento)
        
        # Inferencia
        detecciones = self.inferir_rfdetr(imagen_proc, conf_threshold=0.25)
        count_huecos = len(detecciones)
        
        print(f"Huecos detectados: {count_huecos}")
        
        # Dibujar detecciones
        imagen_resultado = self.dibujar_detecciones(imagen.copy(), detecciones)
        
        # Guardar imagen procesada
        cv2.imwrite(output_path, imagen_resultado)
        print(f"Imagen guardada en: {output_path}")
        
        # Calcular confianza promedio
        confianza_prom = 0.0
        if count_huecos > 0:
            confs = [d['conf'] for d in detecciones]
            confianza_prom = sum(confs) / len(confs)
        
        # Acumular estadísticas
        self.total_huecos_acumulado += count_huecos
        self.imagenes_procesadas += 1
        
        # Guardar en lista de resultados
        self.resultados_inferencia.append({
            "Numero_Imagen": self.imagenes_procesadas,
            "Nombre_Archivo": os.path.basename(imagen_path),
            "Cantidad_Huecos": count_huecos,
            "Confianza_Promedio": round(confianza_prom, 3)
        })
        
        # Callback para UI
        if callback:
            callback(imagen, imagen_resultado, count_huecos, confianza_prom)
        
        return imagen_resultado, count_huecos, confianza_prom
    
    
    def guardar_resultados_excel(self):
        """Guarda UN SOLO Excel al final con totales por imagen y total general."""
        if not self.resultados_inferencia:
            print("No hay detecciones para guardar")
            return
        
        try:
            print("\n" + "="*70)
            print("GENERANDO REPORTE EXCEL")
            print("="*70)
            
            # Crear DataFrame principal
            df = pd.DataFrame(self.resultados_inferencia)
            
            # Agregar fila de totales
            fila_total = pd.DataFrame([{
                "Numero_Imagen": "",
                "Nombre_Archivo": "TOTAL GENERAL",
                "Cantidad_Huecos": self.total_huecos_acumulado,
                "Confianza_Promedio": ""
            }])
            
            df_final = pd.concat([df, fila_total], ignore_index=True)
            
            # Guardar con formato
            with pd.ExcelWriter(self.ruta_excel, engine='openpyxl') as writer:
                df_final.to_excel(writer, index=False, sheet_name='Detecciones por Imagen')
                
                worksheet = writer.sheets['Detecciones por Imagen']
                
                # Ajustar ancho de columnas
                for column in worksheet.columns:
                    max_length = 0
                    column = [cell for cell in column]
                    for cell in column:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(cell.value)
                        except:
                            pass
                    adjusted_width = min(max_length + 2, 50)
                    worksheet.column_dimensions[column[0].column_letter].width = adjusted_width
                
                # Resaltar fila de totales
                from openpyxl.styles import Font, PatternFill, Alignment
                last_row = len(df_final) + 1
                for cell in worksheet[last_row]:
                    cell.font = Font(bold=True, size=13, color="FFFFFF")
                    cell.fill = PatternFill(start_color="E74C3C", end_color="E74C3C", fill_type="solid")
                    cell.alignment = Alignment(horizontal='center', vertical='center')
            
            print(f"\nExcel guardado exitosamente en:")
            print(f"   {self.ruta_excel}")
            print(f"\nRESUMEN FINAL:")
            print(f"   Imágenes procesadas: {self.imagenes_procesadas}")
            print(f"   Total de huecos detectados: {self.total_huecos_acumulado}")
            print(f"   Promedio por imagen: {self.total_huecos_acumulado / max(1, self.imagenes_procesadas):.2f}")
            print("="*70 + "\n")
        
        except Exception as e:
            print(f"Error al guardar Excel: {e}")
            import traceback
            traceback.print_exc()
    
    
    def obtener_estadisticas(self):
        """Retorna estadísticas acumuladas."""
        return {
            'imagenes_procesadas': self.imagenes_procesadas,
            'total_huecos': self.total_huecos_acumulado,
            'promedio_por_imagen': round(self.total_huecos_acumulado / max(1, self.imagenes_procesadas), 2)
        }
