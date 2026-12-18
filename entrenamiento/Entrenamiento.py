import numpy as np
import tensorflow as tf
from pathlib import Path


def leer_csv(ruta):
    """Lee un CSV de 2 columnas (emg1, emg2) sin pandas.
    Salta las filas vacías o que no sean 2 números (p. ej. mensajes "# ...")."""
    filas = []
    with open(ruta, "r", encoding="utf-8", errors="ignore") as f:
        for linea in f:
            partes = linea.strip().split(",")
            if len(partes) < 2:
                continue
            try:
                a, b = float(partes[0]), float(partes[1])
            except ValueError:
                continue
            if np.isfinite(a) and np.isfinite(b):
                filas.append((a, b))
    return np.array(filas, dtype=np.float32).reshape(-1, 2)

# =====================================================================
# 1. CONFIGURACIÓN DE ARCHIVOS Y VENTANAS DE TIEMPO (100 Hz / 200 ms)
# =====================================================================
# 4 gestos: reposo, cerrada, giro derecha, giro izquierda.
# Los números (0, 2, 4, 5) deben coincidir con GESTO_... en LecturaMOV.ino
# Si grabaste los CSV con otros nombres, cámbialos aquí.
# ¿Cuántas grabaciones hay por gesto? Cambia este número si graban más (ej. 5).
# Los archivos deben llamarse Mano_Reposo01.csv ... Mano_Reposo05.csv, etc.
GRABACIONES = 3
PREFIJOS = {0: "Mano_Reposo", 2: "Mano_Cerrada", 4: "Mano_GD", 5: "Mano_GI"}
archivos_gestos = {g: [f"{p}{i:02d}.csv" for i in range(1, GRABACIONES + 1)]
                   for g, p in PREFIJOS.items()}

TAMANO_VENTANA = 20
PASO_VENTANA   = 10

# NUEVO: descarta el primer segundo de cada archivo (la persona aún se acomoda)
MUESTRAS_DESCARTE = 100

# Escala logarítmica: comprime las amplitudes grandes y separa mejor las contracciones
# débiles del reposo. Con sus datos reales subió la precisión realista de LDA de 75 % a 92 %.
# DEBE ser idéntico a extraerYNormalizar() de LecturaMOV.ino.
def comprimir(v):
    return np.log1p(np.maximum(v, 0))

def extraer_caracteristicas(ventana):
    media = np.mean(ventana, axis=0)
    std   = np.std(ventana, axis=0)
    maxi  = np.max(ventana, axis=0)
    pend  = ventana[-1] - ventana[0]
    return np.concatenate([comprimir(media), comprimir(std), comprimir(maxi),
                           np.sign(pend) * np.log1p(np.abs(pend))])

# ---- LIMPIEZA DE ETIQUETAS ----
# En los archivos de gesto hay tramos en que el brazo estaba RELAJADO (la persona
# soltó la fuerza, se cansó, o hizo el gesto de forma intermitente). Esas ventanas
# quedan etiquetadas como "gesto" pero son iguales al reposo y confunden a la IA.
# Se descartan con EL MISMO criterio que usa el detector de reposo de LecturaMOV.ino:
#   MyoWare : media de la ventana < UMBRAL_REPOSO_MYO_PCT
#   Genérico: media de la ventana < media_reposo + FACTOR_UMBRAL * desviación
# Así, lo que en la prótesis se decide como "reposo" tampoco se usa para entrenar gestos.
LIMPIAR_ETIQUETAS     = True
ETIQUETA_REPOSO       = 0
UMBRAL_REPOSO_MYO_PCT = 2.0   # igual que en LecturaMOV.ino
FACTOR_UMBRAL         = 4.0   # igual que en LecturaMOV.ino

# Los CSV se buscan en la carpeta de este script (aunque VS Code lo ejecute desde otra)
CARPETA = Path(__file__).resolve().parent


def ventanas(datos):
    if len(datos) < TAMANO_VENTANA:
        return np.zeros((0, 8), dtype=np.float32)
    return np.array([extraer_caracteristicas(datos[i:i + TAMANO_VENTANA])
                     for i in range(0, len(datos) - TAMANO_VENTANA + 1, PASO_VENTANA)],
                    dtype=np.float32)


def ventana_activa(F, umbral):   # F: características; columnas 0 y 1 = log1p(media de cada sensor)
    u = comprimir(umbral)        # log1p es creciente: comparar en escala log equivale a comparar la media
    return (F[:, 0] > u[0]) | (F[:, 1] > u[1])


# =====================================================================
# 2. CARGA DEL DATASET MULTI-ARCHIVO Y VENTANAS SIN FUGA
# =====================================================================
archivos_leidos = 0
por_archivo = []          # (etiqueta, nombre, ventanas_entrenamiento, ventanas_validacion)
muestras_reposo = []      # señal de los archivos de reposo (para el umbral del genérico)
print(f"Buscando los CSV en: {CARPETA}")

for etiqueta, lista_archivos in archivos_gestos.items():
    for nombre_archivo in lista_archivos:
        try:
            lecturas = leer_csv(CARPETA / nombre_archivo)
            if len(lecturas) == 0:
                continue

            lecturas = lecturas[MUESTRAS_DESCARTE:]

            if etiqueta == ETIQUETA_REPOSO:
                muestras_reposo.append(lecturas)
            corte = int(len(lecturas) * 0.8)
            por_archivo.append((etiqueta, nombre_archivo,
                                ventanas(lecturas[:corte]), ventanas(lecturas[corte:])))
            archivos_leidos += 1
            print(f"Leído correctamente: {nombre_archivo} ({len(lecturas)} muestras)")
        except FileNotFoundError:
            print(f"ADVERTENCIA: No se encontró '{nombre_archivo}'. Se omitirá.")
        except Exception as e:
            print(f"Error procesando '{nombre_archivo}': {e}")

if archivos_leidos == 0:
    print("\nERROR CRÍTICO: No se pudo leer ningún archivo CSV válido.")
    exit()

if LIMPIAR_ETIQUETAS:
    if not muestras_reposo:
        print("\nAVISO: no hay archivos de reposo; no se puede limpiar las etiquetas.")
    else:
        gen = np.concatenate(muestras_reposo)[:, 1]
        umbral_gen = max(gen.mean() + FACTOR_UMBRAL * gen.std(), 1.5 * gen.mean())
        umbral = np.array([UMBRAL_REPOSO_MYO_PCT, umbral_gen])
        print(f"\nLimpieza de etiquetas — umbral de reposo: MyoWare {umbral[0]:.1f} %, genérico {umbral[1]:.1f} mV")
        for i, (e, nombre, Xtr, Xva) in enumerate(por_archivo):
            if e == ETIQUETA_REPOSO:
                continue
            ktr, kva = ventana_activa(Xtr, umbral), ventana_activa(Xva, umbral)
            total = len(Xtr) + len(Xva)
            pct = 100 * (ktr.sum() + kva.sum()) / max(1, total)
            aviso = "   ⚠ casi no hubo contracción en esta grabación" if pct < 30 else ""
            print(f"  {nombre:<22} se conservan {pct:5.1f} % de las ventanas{aviso}")
            por_archivo[i] = (e, nombre, Xtr[ktr], Xva[kva])

X_train_l = [Xtr for _, _, Xtr, _ in por_archivo if len(Xtr)]
y_train_l = [np.full(len(Xtr), e) for e, _, Xtr, _ in por_archivo if len(Xtr)]
X_val_l   = [Xva for _, _, _, Xva in por_archivo if len(Xva)]
y_val_l   = [np.full(len(Xva), e) for e, _, _, Xva in por_archivo if len(Xva)]

X_train = np.vstack(X_train_l).astype(np.float32)
y_train = np.concatenate(y_train_l).astype(np.int32)
X_val   = np.vstack(X_val_l).astype(np.float32)
y_val   = np.concatenate(y_val_l).astype(np.int32)
print(f"\nVentanas de entrenamiento: {len(X_train)}   de validación: {len(X_val)}")
for g in sorted(archivos_gestos):
    print(f"  gesto {g}: {np.sum(y_train == g)} ventanas de entrenamiento")

media = X_train.mean(axis=0)
std = X_train.std(axis=0) + 1e-6
X_train = (X_train - media) / std
X_val   = (X_val   - media) / std

# =====================================================================
# 3. ENTRENAMIENTO KERAS Y EXPORTACIÓN EN C++ PURO
# =====================================================================
clases_unicas = sorted(list(archivos_gestos.keys()))
mapa_clases = {clase_original: i for i, clase_original in enumerate(clases_unicas)}
num_clases = len(clases_unicas)

y_train_mapeado = np.array([mapa_clases[y] for y in y_train])
y_val_mapeado   = np.array([mapa_clases[y] for y in y_val])

modelo = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(8,)),
    tf.keras.layers.Dense(16, activation='relu', name="c1"),
    tf.keras.layers.Dense(8,  activation='relu', name="c2"),
    tf.keras.layers.Dense(num_clases, activation='softmax', name="salida")
])

modelo.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
modelo.fit(X_train, y_train_mapeado, epochs=50, batch_size=16, validation_data=(X_val, y_val_mapeado), verbose=1)

# ---------------------------------------------------------------------
# AYUDA PARA ELEGIR UMBRAL_CONFIANZA (LecturaMOV.ino)
# No cambia modelo_ia.h: solo informa, con los datos de validación,
# qué pasa con cada umbral posible.
# ---------------------------------------------------------------------
prob = modelo.predict(X_val, verbose=0)
conf = prob.max(axis=1)
acierto = prob.argmax(axis=1) == y_val_mapeado
print("\nPrecisión de validación sin rechazo: {:.1f} %".format(100 * acierto.mean()))
print("Umbral | ventanas aceptadas | precisión en las aceptadas | errores que se evitan")
for u in (0.5, 0.6, 0.7, 0.8, 0.9):
    acep = conf >= u
    if acep.sum() == 0:
        print(f"  {u:.1f}  |   0 %  (la red nunca está tan segura)")
        continue
    evitados = (~acierto & ~acep).sum() / max(1, (~acierto).sum())
    print(f"  {u:.1f}  |      {100 * acep.mean():5.1f} %       |"
          f"          {100 * acierto[acep].mean():5.1f} %          |      {100 * evitados:5.1f} %")
print("Elige el umbral con alta precisión sin rechazar demasiadas ventanas (idealmente > 80 % aceptadas).")

W1, B1 = modelo.get_layer("c1").get_weights()
W2, B2 = modelo.get_layer("c2").get_weights()
W3, B3 = modelo.get_layer("salida").get_weights()

def vec_a_cpp(vec): return "{ " + ", ".join([f"{v:.6f}f" for v in vec]) + " }"
def mat_a_cpp(mat):
    filas = ["  { " + ", ".join([f"{v:.6f}f" for v in fila]) + " }" for fila in mat]
    return "{\n" + ",\n".join(filas) + "\n}"

arr_mapa = [0]*num_clases
for orig, map_idx in mapa_clases.items():
    arr_mapa[map_idx] = orig

# CORREGIDO: MAPA_CLASES se exporta como enteros (antes salía 0.000000, 1.000000...)
mapa_cpp = "{ " + ", ".join(str(int(c)) for c in arr_mapa) + " }"

codigo_cpp = f"""#ifndef MODELO_IA_H
#define MODELO_IA_H

// Este modelo usa características en escala logarítmica (log1p).
// LecturaMOV.ino exige esta marca para no usar un modelo antiguo.
#define CARACTERISTICAS_LOG 1

const int NUM_CLASES = {num_clases};
const int MAPA_CLASES[{num_clases}] = {mapa_cpp};
const float IA_MEDIA[8] = {vec_a_cpp(media)};
const float IA_STD[8]   = {vec_a_cpp(std)};

const float IA_W1[8][16] = {mat_a_cpp(W1)};
const float IA_B1[16]    = {vec_a_cpp(B1)};
const float IA_W2[16][8] = {mat_a_cpp(W2)};
const float IA_B2[8]     = {vec_a_cpp(B2)};
const float IA_W3[8][{num_clases}] = {mat_a_cpp(W3)};
const float IA_B3[{num_clases}]    = {vec_a_cpp(B3)};
#endif
"""
with open("modelo_ia.h", "w") as f:
    f.write(codigo_cpp)
print("\n¡Matriz C++ 'modelo_ia.h' generada con éxito!")
