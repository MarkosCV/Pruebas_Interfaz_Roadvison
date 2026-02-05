'''
-----------------------------------------------------------------------------------------------------------------------------------------------
------------------------------------------------ RoadVision - Interfaz para Imágenes ----------------------------------------------------------
-------------------------------------------------------- Grupo de investigación Gepar ---------------------------------------------------------
----------------------------------------------------------- Universidad de Antioquia ----------------------------------------------------------
------------------------------------------------------------- Medellín, Colombia --------------------------------------------------------------
---------------------------------------------------------------- Febrero, 2026 -----------------------------------------------------------------
-----------------------------------------------------------------------------------------------------------------------------------------------
'''

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from backend_roadvision import RoadVisionProcessor
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import cv2


class RoadVisionApp:
    '''Interfaz gráfica para detección de huecos en imágenes de pavimento.'''
    
    def __init__(self, root):
        self.root = root
        self.root.title("RoadVision - Detección de Huecos en Pavimento")
        self.root.geometry("1400x850")
        self.root.configure(bg="#2C3E50")
        self.root.resizable(False, False)
        
        # Variables
        self.procesador = None
        self.imagenes_a_procesar = []
        self.carpeta_salida = None
        
        # Variables de interfaz
        self.var_estado = tk.StringVar(value="Listo para comenzar")
        self.cant_huecos_actual = tk.StringVar(value="0")
        self.total_huecos = tk.StringVar(value="0")
        self.total_imagenes = tk.StringVar(value="0")
        self.promedio_huecos = tk.StringVar(value="0.00")
        
        # Configuración del modelo
        self.model_path = r"D:\MarcosCV\pruebas_interfaz\best_ema.pth"
        self.num_classes = 1
        self.metodo_preprocesamiento = 'completo'
        
        self.crear_interfaz()
    
    
    def crear_interfaz(self):
        '''Construye la interfaz gráfica.'''
        
        # HEADER
        frame_header = tk.Frame(self.root, bg="#34495E", height=70)
        frame_header.pack(fill=tk.X, padx=10, pady=10)
        frame_header.pack_propagate(False)
        
        tk.Label(
            frame_header,
            text="RoadVision",
            font=("Arial", 22, "bold"),
            fg="#ECF0F1",
            bg="#34495E"
        ).pack(side=tk.LEFT, padx=20)
        
        tk.Label(
            frame_header,
            text="Detección de Huecos en Imágenes de Pavimento",
            font=("Arial", 13),
            fg="#BDC3C7",
            bg="#34495E"
        ).pack(side=tk.LEFT, padx=10)
        
        # ÁREA DE VISUALIZACIÓN
        frame_visualizacion = tk.Frame(self.root, bg="#2C3E50")
        frame_visualizacion.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Imagen Original (ANTES)
        frame_original = tk.LabelFrame(
            frame_visualizacion,
            text="Imagen Original (ANTES)",
            font=("Arial", 12, "bold"),
            fg="#ECF0F1",
            bg="#34495E",
            bd=3,
            relief="ridge"
        )
        frame_original.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.label_original = tk.Label(
            frame_original,
            bg="#1C2833",
            text="Esperando imagen...",
            fg="#7F8C8D",
            font=("Arial", 12)
        )
        self.label_original.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Imagen con Detecciones (DESPUÉS)
        frame_detecciones = tk.LabelFrame(
            frame_visualizacion,
            text="Con Detecciones (DESPUÉS)",
            font=("Arial", 12, "bold"),
            fg="#ECF0F1",
            bg="#34495E",
            bd=3,
            relief="ridge"
        )
        frame_detecciones.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.label_detecciones = tk.Label(
            frame_detecciones,
            bg="#1C2833",
            text="Sin detecciones aún",
            fg="#7F8C8D",
            font=("Arial", 12)
        )
        self.label_detecciones.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # PANEL DE CONTROL
        frame_control = tk.Frame(self.root, bg="#34495E", bd=3, relief="ridge")
        frame_control.pack(fill=tk.X, padx=10, pady=10)
        
        # Fila 1: Botones de carga
        frame_botones = tk.Frame(frame_control, bg="#34495E")
        frame_botones.pack(pady=10)
        
        tk.Button(
            frame_botones,
            text="Cargar Imagen(es)",
            command=self.cargar_imagenes,
            bg="#3498DB",
            fg="white",
            font=("Arial", 12, "bold"),
            width=20,
            height=2,
            cursor="hand2"
        ).pack(side=tk.LEFT, padx=10)
        
        tk.Button(
            frame_botones,
            text="Seleccionar Carpeta de Salida",
            command=self.seleccionar_carpeta_salida,
            bg="#16A085",
            fg="white",
            font=("Arial", 12, "bold"),
            width=25,
            height=2,
            cursor="hand2"
        ).pack(side=tk.LEFT, padx=10)
        
        tk.Button(
            frame_botones,
            text="PROCESAR IMÁGENES",
            command=self.procesar_todas,
            bg="#E74C3C",
            fg="white",
            font=("Arial", 12, "bold"),
            width=20,
            height=2,
            cursor="hand2"
        ).pack(side=tk.LEFT, padx=10)
        
        # Fila 2: Estadísticas
        frame_estadisticas = tk.LabelFrame(
            frame_control,
            text="Estadísticas de Detección",
            font=("Arial", 11, "bold"),
            fg="#ECF0F1",
            bg="#34495E",
            bd=2
        )
        frame_estadisticas.pack(pady=10, padx=20, fill=tk.X)
        
        # Grid de estadísticas
        stats_grid = tk.Frame(frame_estadisticas, bg="#34495E")
        stats_grid.pack(pady=10, padx=10)
        
        # Huecos en imagen actual
        tk.Label(
            stats_grid,
            text="Huecos (Imagen Actual):",
            bg="#34495E",
            fg="#F39C12",
            font=("Arial", 11, "bold")
        ).grid(row=0, column=0, sticky="e", padx=10, pady=5)
        
        tk.Label(
            stats_grid,
            textvariable=self.cant_huecos_actual,
            bg="#34495E",
            fg="#ECF0F1",
            font=("Arial", 18, "bold")
        ).grid(row=0, column=1, sticky="w", padx=10, pady=5)
        
        # Total de imágenes
        tk.Label(
            stats_grid,
            text="Total Imágenes Procesadas:",
            bg="#34495E",
            fg="#3498DB",
            font=("Arial", 11, "bold")
        ).grid(row=0, column=2, sticky="e", padx=10, pady=5)
        
        tk.Label(
            stats_grid,
            textvariable=self.total_imagenes,
            bg="#34495E",
            fg="#ECF0F1",
            font=("Arial", 18, "bold")
        ).grid(row=0, column=3, sticky="w", padx=10, pady=5)
        
        # Total de huecos
        tk.Label(
            stats_grid,
            text="TOTAL Huecos Detectados:",
            bg="#34495E",
            fg="#E74C3C",
            font=("Arial", 11, "bold")
        ).grid(row=1, column=0, sticky="e", padx=10, pady=5)
        
        tk.Label(
            stats_grid,
            textvariable=self.total_huecos,
            bg="#34495E",
            fg="#ECF0F1",
            font=("Arial", 18, "bold")
        ).grid(row=1, column=1, sticky="w", padx=10, pady=5)
        
        # Promedio
        tk.Label(
            stats_grid,
            text="Promedio por Imagen:",
            bg="#34495E",
            fg="#9B59B6",
            font=("Arial", 11, "bold")
        ).grid(row=1, column=2, sticky="e", padx=10, pady=5)
        
        tk.Label(
            stats_grid,
            textvariable=self.promedio_huecos,
            bg="#34495E",
            fg="#ECF0F1",
            font=("Arial", 18, "bold")
        ).grid(row=1, column=3, sticky="w", padx=10, pady=5)
        
        # Fila 3: Barra de progreso y estado
        frame_progreso = tk.Frame(frame_control, bg="#34495E")
        frame_progreso.pack(pady=10)
        
        self.progress = ttk.Progressbar(frame_progreso, length=800, mode="determinate")
        self.progress.pack(pady=5)
        
        self.label_estado = tk.Label(
            frame_progreso,
            textvariable=self.var_estado,
            bg="#34495E",
            fg="#ECF0F1",
            font=("Arial", 10)
        )
        self.label_estado.pack(pady=5)
    
    
    def cargar_imagenes(self):
        '''Carga una o múltiples imágenes.'''
        rutas = filedialog.askopenfilenames(
            title="Seleccionar Imagen(es) de Pavimento",
            filetypes=[
                ("Imágenes", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("Todos los archivos", "*.*")
            ]
        )
        if rutas:
            self.imagenes_a_procesar = list(rutas)
            num_imagenes = len(self.imagenes_a_procesar)
            self.var_estado.set(f"{num_imagenes} imagen(es) cargada(s)")
            messagebox.showinfo(
                "Imágenes Cargadas",
                f"Se cargaron {num_imagenes} imagen(es) para procesar"
            )
            
            # Mostrar primera imagen
            if num_imagenes > 0:
                self.mostrar_imagen_original(self.imagenes_a_procesar[0])
    
    
    def seleccionar_carpeta_salida(self):
        '''Selecciona carpeta donde guardar imágenes procesadas.'''
        carpeta = filedialog.askdirectory(title="Seleccionar Carpeta de Salida")
        if carpeta:
            self.carpeta_salida = carpeta
            self.var_estado.set(f"Salida: {os.path.basename(carpeta)}")
            messagebox.showinfo("Carpeta Seleccionada", f"Las imágenes se guardarán en:\n{carpeta}")
    
    
    def mostrar_imagen_original(self, ruta_imagen):
        '''Muestra imagen original en el panel izquierdo.'''
        try:
            img = Image.open(ruta_imagen)
            img.thumbnail((650, 400))
            img_tk = ImageTk.PhotoImage(img)
            self.label_original.configure(image=img_tk, text="")
            self.label_original.image = img_tk
        except Exception as e:
            print(f"Error mostrando imagen: {e}")
    
    
    def procesar_todas(self):
        '''Procesa todas las imágenes cargadas.'''
        if not self.imagenes_a_procesar:
            messagebox.showwarning("Aviso", "Primero carga una o más imágenes.")
            return
        if not self.carpeta_salida:
            messagebox.showwarning("Aviso", "Selecciona la carpeta de salida.")
            return
        
        # Resetear estadísticas
        self.var_estado.set("Inicializando procesador...")
        self.progress["value"] = 0
        
        def worker():
            try:
                # Crear procesador con RF-DETR
                self.procesador = RoadVisionProcessor(
                    model_path=self.model_path,
                    num_classes=self.num_classes,
                    metodo_preprocesamiento=self.metodo_preprocesamiento
                )
                
                num_imagenes = len(self.imagenes_a_procesar)
                
                for idx, ruta_imagen in enumerate(self.imagenes_a_procesar):
                    nombre_archivo = os.path.basename(ruta_imagen)
                    nombre_sin_ext, ext = os.path.splitext(nombre_archivo)
                    
                    # Ruta de salida
                    output_path = os.path.join(
                        self.carpeta_salida,
                        f"{nombre_sin_ext}_detectado{ext}"
                    )
                    
                    # Actualizar estado
                    self.root.after(0, lambda: self.var_estado.set(
                        f"Procesando imagen {idx + 1}/{num_imagenes}: {nombre_archivo}"
                    ))
                    
                    # Procesar imagen
                    self.procesador.procesar_imagen(
                        imagen_path=ruta_imagen,
                        output_path=output_path,
                        callback=self.actualizar_interfaz
                    )
                    
                    # Actualizar progreso
                    progreso = ((idx + 1) / num_imagenes) * 100
                    self.root.after(0, lambda p=progreso: self.actualizar_progreso(p))
                
                # Generar Excel al final
                self.procesador.guardar_resultados_excel()
                
                # Obtener estadísticas finales
                stats = self.procesador.obtener_estadisticas()
                
                # Actualizar totales
                self.root.after(0, lambda: self.total_imagenes.set(str(stats['imagenes_procesadas'])))
                self.root.after(0, lambda: self.total_huecos.set(str(stats['total_huecos'])))
                self.root.after(0, lambda: self.promedio_huecos.set(f"{stats['promedio_por_imagen']:.2f}"))
                
                # Finalización
                self.root.after(0, lambda: self.var_estado.set("Procesamiento completado - Excel generado"))
                
                # Ruta del Excel generado
                ruta_excel = self.procesador.ruta_excel
                
                self.root.after(0, lambda: messagebox.showinfo(
                    "Proceso Completado",
                    f"Se procesaron {stats['imagenes_procesadas']} imagen(es)\n\n"
                    f"TOTAL DE HUECOS DETECTADOS: {stats['total_huecos']}\n"
                    f"Promedio por imagen: {stats['promedio_por_imagen']:.2f}\n\n"
                    f"Imágenes guardadas en:\n{self.carpeta_salida}\n\n"
                    f"Excel guardado en:\n{ruta_excel}"
                ))
            
            except Exception as e:
                error_msg = f"Error durante el procesamiento:\n\n{str(e)}"
                print(error_msg)
                import traceback
                traceback.print_exc()
                self.root.after(0, lambda: self.var_estado.set("Error en el procesamiento"))
                self.root.after(0, lambda: messagebox.showerror("Error", error_msg))
        
        # Iniciar hilo
        threading.Thread(target=worker, daemon=True).start()
    
    
    def actualizar_progreso(self, porcentaje):
        '''Actualiza barra de progreso.'''
        self.progress["value"] = porcentaje
    
    
    def actualizar_interfaz(self, imagen_original, imagen_procesada, count_huecos, confianza):
        '''Actualiza interfaz con resultados de detección.'''
        def _update():
            try:
                # Mostrar imagen original (ANTES)
                img_original = Image.fromarray(cv2.cvtColor(imagen_original, cv2.COLOR_BGR2RGB))
                img_original.thumbnail((650, 400))
                img_tk_original = ImageTk.PhotoImage(img_original)
                self.label_original.configure(image=img_tk_original, text="")
                self.label_original.image = img_tk_original
                
                # Mostrar imagen procesada (DESPUÉS)
                img_procesada = Image.fromarray(cv2.cvtColor(imagen_procesada, cv2.COLOR_BGR2RGB))
                img_procesada.thumbnail((650, 400))
                img_tk_procesada = ImageTk.PhotoImage(img_procesada)
                self.label_detecciones.configure(image=img_tk_procesada, text="")
                self.label_detecciones.image = img_tk_procesada
                
                # Actualizar contador actual
                self.cant_huecos_actual.set(str(count_huecos))
            
            except Exception as e:
                print(f"Error actualizando interfaz: {e}")
        
        self.root.after(0, _update)


if __name__ == "__main__":
    root = tk.Tk()
    app = RoadVisionApp(root)
    root.mainloop()
