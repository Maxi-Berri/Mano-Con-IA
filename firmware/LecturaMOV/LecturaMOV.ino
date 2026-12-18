// =====================================================================
// PRÓTESIS MIOELÉCTRICA - CONTROL CON IA  (Teensy 4.1 + PCA9685)
// PASO 3 = paso 2 + características en escala logarítmica
// Requiere en la misma carpeta: modelo_ia.h (generado por Entrenamiento.py
// con datos grabados usando CapturaEMG.ino)
// =====================================================================
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <math.h>
#include "modelo_ia.h"

// PASO 3: características en escala logarítmica.
// Si aparece este error, el modelo_ia.h es de una versión SIN logaritmo:
// la red recibiría números distintos a los que aprendió y confundiría los gestos.
// Vuelve a correr el Entrenamiento.py de esta carpeta y copia aquí el modelo_ia.h nuevo.
#ifndef CARACTERISTICAS_LOG
#error "modelo_ia.h SIN logaritmo: vuelve a correr el Entrenamiento.py del paso 3 y copia el modelo_ia.h nuevo"
#endif

// =====================================================================
// 1. CONFIGURACIÓN
// =====================================================================
// ---- Bus I2C del PCA9685 ----
// Teensy 4.1:  Wire  -> SDA pin 18, SCL pin 19
//              Wire2 -> SDA pin 25, SCL pin 24   (el que se usa aquí)
// Si vuelven a conectar el PCA en 18/19, cambien Wire2 por Wire en esta línea.
#define BUS_PCA Wire2
Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(0x40, BUS_PCA);

const int SERVOMIN = 150;   // pulso para 0°
const int SERVOMAX = 600;   // pulso para 180°

const int PIN_MYOWARE  = A1;
const int PIN_GENERICO = A0;

// ¡AJUSTA A TU CONEXIÓN! (igual que en CapturaEMG.ino)
const bool MYOWARE_ES_RAW  = true;   // true = pin RAW · false = pin SIG (MyoWare 1.0)
const bool GENERICO_ES_RAW = true;   // true  = señal cruda

// =====================================================================
// FILTROS EMG a 1 kHz -> 100 Hz hacia la IA
//   Canal 1 (MyoWare): cadena de MyoWare_ESP32_filtro.ino, sale en %
//   Canal 2 (genérico): mediana + pasa-altos + notch 50/100 Hz + envolvente, en mV
// (DEBE SER IDÉNTICO en CapturaEMG.ino y LecturaMOV.ino)
// =====================================================================
const float FS_INTERNA = 1000.0f;   // Hz reales del ADC
const int   DIEZMADO   = 10;        // 1000 / 10 = 100 Hz hacia la IA

struct Biquad {
  float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1 = 0, z2 = 0;

  void notch(float f0, float fs, float Q) {
    float w0 = 2.0f * M_PI * f0 / fs, c = cosf(w0), al = sinf(w0) / (2.0f * Q);
    float a0 = 1.0f + al;
    b0 = 1.0f / a0;  b1 = -2.0f * c / a0;  b2 = 1.0f / a0;
    a1 = -2.0f * c / a0;  a2 = (1.0f - al) / a0;
  }
  void pasaAltos(float fc, float fs, float Q = 0.7071f) {
    float w0 = 2.0f * M_PI * fc / fs, c = cosf(w0), al = sinf(w0) / (2.0f * Q);
    float a0 = 1.0f + al;
    b0 = (1.0f + c) / 2.0f / a0;  b1 = -(1.0f + c) / a0;  b2 = b0;
    a1 = -2.0f * c / a0;  a2 = (1.0f - al) / a0;
  }
  float procesar(float x) {
    float y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    return y;
  }
};

// Media móvil de 20 ms: anula 50, 100, 150... Hz y suaviza
struct MediaMovil {
  static const int N = 20;
  float buf[N] = {0};
  float suma = 0;
  int idx = 0;
  float procesar(float x) {
    suma += x - buf[idx];
    buf[idx] = x;
    idx = (idx + 1) % N;
    return suma / N;
  }
};

// Mediana de 5 muestras (5 ms a 1 kHz): elimina PICOS cortos (ruido de
// servos, chispazos de contacto) sin deformar la señal muscular.
struct Mediana5 {
  float buf[5] = {0};
  int idx = 0;
  float procesar(float x) {
    buf[idx] = x;
    idx = (idx + 1) % 5;
    float t[5];
    for (int i = 0; i < 5; i++) t[i] = buf[i];
    for (int i = 1; i < 5; i++) {          // ordenamiento por inserción
      float v = t[i]; int j = i - 1;
      while (j >= 0 && t[j] > v) { t[j + 1] = t[j]; j--; }
      t[j + 1] = v;
    }
    return t[2];                            // valor del medio
  }
};

// Mediana de 3 (3 ms): quita picos de 1 muestra en la señal CRUDA
// deformando muy poco las frecuencias de 50/100 Hz.
struct Mediana3 {
  float b[3] = {0};
  int i = 0;
  float procesar(float x) {
    b[i] = x;
    i = (i + 1) % 3;
    float lo = fminf(b[0], b[1]), hi = fmaxf(b[0], b[1]);
    return fmaxf(lo, fminf(hi, b[2]));      // valor del medio
  }
};

struct CanalEMG {
  bool esRaw;
  Mediana3 med3;
  Mediana5 med;
  Biquad hp, hp2, notch50, notch100;   // hp + hp2 = pasa-altos de 4º orden
  MediaMovil mm;
  CanalEMG(bool raw) : esRaw(raw) {
    // Butterworth de 4º orden a 20 Hz = dos biquads en cascada
    hp.pasaAltos(20.0f, FS_INTERNA, 0.5412f);
    hp2.pasaAltos(20.0f, FS_INTERNA, 1.3065f);
    notch50.notch(50.0f, FS_INTERNA, 30.0f);
    notch100.notch(100.0f, FS_INTERNA, 30.0f);  // 2º armónico / rizado de fuente
  }
  float procesar(float mV) {
    float x = mV;
    if (esRaw) {
      // Señal cruda: los filtros lineales van ANTES de la mediana, porque la
      // mediana deformaría la onda de 50/100 Hz y el notch ya no la eliminaría.
      x = med3.procesar(x);      // picos cortos (mediana suave)
      x = hp.procesar(x);        // quita DC y artefactos de movimiento
      x = hp2.procesar(x);       // (2ª etapa: corte más fuerte bajo 20 Hz)
      x = notch50.procesar(x);   // quita red eléctrica (50 Hz)
      x = notch100.procesar(x);  // quita 100 Hz ANTES de rectificar
      x = fabsf(x);              // rectifica
      x = med.procesar(x);       // quita picos (sobre la señal ya rectificada)
    } else {
      x = med.procesar(x);       // quita picos
      x = notch50.procesar(x);   // la envolvente ya viene rectificada
      x = notch100.procesar(x);
    }
    return mm.procesar(x);
  }
};

// =====================================================================
// CANAL MYOWARE — misma cadena que MyoWare_ESP32_filtro.ino
// Trabaja en cuentas del ADC (0-4095, igual que en el ESP32) y entrega la
// señal en % de TU contracción máxima (0-120 %) + estado CONTRAE/REPOSO.
//   MYOWARE_ES_RAW = true  (pin RAW): pasa-altos 20 Hz + rechaza-banda 50 Hz
//                                     + rectificación + pasa-bajos 4 Hz (4º orden)
//   MYOWARE_ES_RAW = false (pin SIG): pasa-bajos 5 Hz (4º orden)
// Calibración al encender (sigue los mensajes del Monitor Serie):
//   1) 5 s quieto  2) 3 s RELAJADO  3) 3 s APRIETA FUERTE
// Escribe "c" en el Monitor Serie, o presiona el PULSADOR (pin 2), para recalibrar.
// =====================================================================
const float MW_RED_HZ          = 50.0f;   // Chile: 50 Hz
const float MW_UMBRAL_ON_MIN   = 15.0f;   // % mínimo para detectar contracción
const float MW_FACTOR_RUIDO_ON = 5.0f;    // UmbralOn también > 5 veces el ruido del reposo
const float MW_RELACION_OFF    = 0.5f;    // UmbralOff = 50 % del UmbralOn
const int   MW_MS_ON  = 60;               // ms sobre UmbralOn para confirmar CONTRAE
const int   MW_MS_OFF = 120;              // ms bajo UmbralOff para confirmar REPOSO
const long  MW_MS_ESTABILIZAR = 5000;
const long  MW_MS_REPOSO      = 3000;
const long  MW_MS_MAXIMO      = 3000;

// ---- RANGO FIJO del MyoWare (escala de % igual en todas las sesiones) ----
// El % del MyoWare se calcula respecto a lo fuerte que apretaron al calibrar:
//   % = (señal - reposo) / (máximo de la calibración - reposo) x 100
// Si un día aprietan más fuerte al calibrar, el MISMO gesto da un % menor, y la
// red ve números distintos a los que aprendió. Con un rango fijo, la escala es
// siempre la misma y ya no importa cuánta fuerza hagan al encender.
//   0      -> se calibra el máximo en cada encendido (como antes)
//   > 0    -> se usa este valor y se salta el paso "APRIETA"
// Cómo obtener el valor: calibren un par de veces con RANGO_FIJO_MYO = 0,
// apretando con fuerza firme pero cómoda; el Monitor Serie muestra "Rango: X".
// Copien un valor típico aquí, IGUAL en CapturaEMG.ino y en LecturaMOV.ino.
// Si cambian la ganancia (potenciómetro) o la posición del MyoWare, mídanlo de nuevo.
const float RANGO_FIJO_MYO = 0;

// Biquad en forma directa I (igual que en el ESP32), con arranque "asentado"
struct BiquadMW {
  float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
  float x1 = 0, x2 = 0, y1 = 0, y2 = 0;

  float procesar(float x) {
    float y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = x;
    y2 = y1; y1 = y;
    return y;
  }
  void reiniciar(float valor) {
    x1 = x2 = valor;
    float ganDC = (b0 + b1 + b2) / (1 + a1 + a2);
    y1 = y2 = valor * ganDC;
  }
  void ajustar(float nb0, float nb1, float nb2, float a0, float na1, float na2) {
    b0 = nb0 / a0; b1 = nb1 / a0; b2 = nb2 / a0;
    a1 = na1 / a0; a2 = na2 / a0;
  }
  void pasaBajos(float fc, float q) {
    float w = 2.0f * (float)M_PI * fc / FS_INTERNA, c = cosf(w), al = sinf(w) / (2 * q);
    ajustar((1 - c) / 2, 1 - c, (1 - c) / 2, 1 + al, -2 * c, 1 - al);
  }
  void pasaAltos(float fc, float q) {
    float w = 2.0f * (float)M_PI * fc / FS_INTERNA, c = cosf(w), al = sinf(w) / (2 * q);
    ajustar((1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + al, -2 * c, 1 - al);
  }
  void rechazaBanda(float fc, float q) {
    float w = 2.0f * (float)M_PI * fc / FS_INTERNA, c = cosf(w), al = sinf(w) / (2 * q);
    ajustar(1, -2 * c, 1, 1 + al, -2 * c, 1 - al);
  }
};

struct CanalMyoWare {
  enum Fase { ESTABILIZANDO, CAL_REPOSO, CAL_MAXIMO, MIDIENDO };

  bool modoRaw;
  BiquadMW fPasaAltos, fNotch, fPasaBajos1, fPasaBajos2;
  Fase fase = ESTABILIZANDO;
  long nFase = 0;                 // muestras (= ms) dentro de la fase actual
  bool configurado = false;

  double sumaCal = 0, sumaCal2 = 0;
  long nCal = 0;
  float maximoCal = 0;

  float lineaBase = 0;            // reposo (se ajusta solo mientras estás relajado)
  float ruido = 1;                // desviación estándar del reposo
  float rango = 1;                // máximo - reposo
  float umbralOn = 20, umbralOff = 10;
  bool contrae = false;
  int msCondicion = 0;
  float pct = 0;                  // última salida en %

  CanalMyoWare(bool raw) : modoRaw(raw) {}

  bool listo() const { return fase == MIDIENDO; }
  void recalibrar() { configurado = false; }   // se reinicia en la próxima muestra

  void configurar(int inicial) {
    fPasaAltos.pasaAltos(20.0f, 0.7071f);
    fNotch.rechazaBanda(MW_RED_HZ, 10.0f);
    float fc = modoRaw ? 4.0f : 5.0f;
    fPasaBajos1.pasaBajos(fc, 0.5412f);        // dos etapas = Butterworth de 4º orden
    fPasaBajos2.pasaBajos(fc, 1.3066f);

    fPasaAltos.reiniciar(inicial);
    fNotch.reiniciar(0);
    float arranque = modoRaw ? 0 : inicial;
    fPasaBajos1.reiniciar(arranque);
    fPasaBajos2.reiniciar(arranque);

    configurado = true;
    contrae = false;
    pct = 0;
    cambiarFase(ESTABILIZANDO);
  }

  // Envolvente filtrada (en cuentas del ADC)
  float filtrar(float x) {
    if (modoRaw) {
      x = fPasaAltos.procesar(x);   // quita la componente continua (~1,65 V) y el movimiento
      x = fNotch.procesar(x);       // quita los 50 Hz
      x = fabsf(x);                 // rectificación de onda completa
    }
    x = fPasaBajos1.procesar(x);    // suaviza -> envolvente
    x = fPasaBajos2.procesar(x);
    return x;
  }

  void cambiarFase(Fase nueva) {
    fase = nueva;
    nFase = 0;
    sumaCal = 0; sumaCal2 = 0; nCal = 0; maximoCal = 0;
    if (nueva == ESTABILIZANDO) Serial.println("# MyoWare 1/3 Quieto 5 s: estabilizando filtros...");
    if (nueva == CAL_REPOSO)    Serial.println("# MyoWare 2/3 RELAJA el musculo 3 s...");
    if (nueva == CAL_MAXIMO)    Serial.println("# MyoWare 3/3 APRIETA FUERTE 3 s...");
  }

  void terminarCalibracion() {
    if (RANGO_FIJO_MYO > 0) {
      rango = RANGO_FIJO_MYO;
      Serial.print("# Usando RANGO FIJO del MyoWare: "); Serial.println(rango, 0);
    } else {
      rango = maximoCal - lineaBase;
    }
    float rangoMinimo = 10 * ruido;
    if (RANGO_FIJO_MYO <= 0 && (rango < rangoMinimo || rango < 50)) {
      Serial.println("# AVISO: casi no hubo diferencia entre reposo y contraccion.");
      Serial.println("#        Revisa electrodos/ganancia y escribe c para repetir.");
      rango = fmaxf(rangoMinimo, 50.0f);
    }
    float ruidoPct = ruido / rango * 100.0f;
    umbralOn  = fmaxf(MW_UMBRAL_ON_MIN, MW_FACTOR_RUIDO_ON * ruidoPct);
    umbralOff = fmaxf(umbralOn * MW_RELACION_OFF, 3.0f * ruidoPct);

    Serial.print("# Reposo: ");     Serial.print(lineaBase, 0);
    Serial.print("  Ruido: ");      Serial.print(ruido, 1);
    Serial.print("  Maximo: ");     Serial.print(maximoCal, 0);
    Serial.print("  Rango: ");      Serial.print(rango, 0);
    Serial.print("  UmbralOn: ");   Serial.print(umbralOn, 1);
    Serial.print("%  UmbralOff: "); Serial.print(umbralOff, 1);
    Serial.println("%");
    Serial.println("# Listo. Contrae y relaja.");

    contrae = false;
    msCondicion = 0;
    fase = MIDIENDO;
    nFase = 0;
  }

  // Procesa UNA muestra del ADC (cuentas) a 1 kHz.
  // Devuelve la señal en % de la contracción máxima (0 mientras calibra).
  float procesar(int cuentas) {
    if (!configurado) configurar(cuentas);
    float env = filtrar(cuentas);
    nFase++;

    switch (fase) {
      case ESTABILIZANDO:
        if (nFase >= MW_MS_ESTABILIZAR) cambiarFase(CAL_REPOSO);
        return 0;
      case CAL_REPOSO:
        sumaCal += env; sumaCal2 += (double)env * env; nCal++;
        if (nFase >= MW_MS_REPOSO) {
          lineaBase = sumaCal / nCal;
          double var = sumaCal2 / nCal - (double)lineaBase * lineaBase;
          ruido = sqrt(var > 1.0 ? var : 1.0);
          if (RANGO_FIJO_MYO > 0) terminarCalibracion();   // rango fijo: sin paso "APRIETA"
          else cambiarFase(CAL_MAXIMO);
        }
        return 0;
      case CAL_MAXIMO:
        if (env > maximoCal) maximoCal = env;
        if (nFase >= MW_MS_MAXIMO) terminarCalibracion();
        return 0;
      case MIDIENDO:
        break;
    }

    // Señal normalizada en % de la contracción máxima
    pct = (env - lineaBase) / rango * 100.0f;
    if (pct < 0) pct = 0;
    if (pct > 120) pct = 120;

    // La línea base sigue lentamente al reposo para compensar la deriva
    if (!contrae && pct < umbralOff) lineaBase += 0.0005f * (env - lineaBase);  // ~2 s

    // Detección con histéresis y tiempos mínimos (1 muestra = 1 ms)
    if (!contrae) {
      if (pct > umbralOn) { if (++msCondicion >= MW_MS_ON)  { contrae = true;  msCondicion = 0; } }
      else msCondicion = 0;
    } else {
      if (pct < umbralOff) { if (++msCondicion >= MW_MS_OFF) { contrae = false; msCondicion = 0; } }
      else msCondicion = 0;
    }
    return pct;
  }
};

struct MuestreadorEMG {
  int pin1, pin2;
  CanalMyoWare myo;       // canal 1: MyoWare  -> cadena del ESP32, sale en %
  CanalEMG c2;            // canal 2: genérico -> cadena anterior, sale en mV
  unsigned long tPrev = 0;
  int cuenta = 0;
  float emg1 = 0, emg2 = 0;

  MuestreadorEMG(int p1, bool raw1, int p2, bool raw2)
    : pin1(p1), pin2(p2), myo(raw1), c2(raw2) {}

  // Llamar en cada loop(). Devuelve true cada 10 ms con emg1 (%) / emg2 (mV) listos.
  bool actualizar() {
    unsigned long ahora = micros();
    if (ahora - tPrev < 1000) return false;   // 1 kHz
    tPrev += 1000;                             // sin deriva
    float f1 = myo.procesar(analogRead(pin1));                      // cuentas -> %
    float f2 = c2.procesar(analogRead(pin2) * (3300.0f / 4095.0f)); // mV
    if (++cuenta >= DIEZMADO) {
      cuenta = 0;
      emg1 = f1;
      emg2 = f2;
      return true;
    }
    return false;
  }
};

MuestreadorEMG emg(PIN_MYOWARE, MYOWARE_ES_RAW, PIN_GENERICO, GENERICO_ES_RAW);

// =====================================================================
// PULSADOR DE CALIBRACIÓN Y LED DE ESTADO
// Pulsador: una pata al pin PIN_BOTON_CAL y la otra a GND (sin resistencia:
// se usa la resistencia interna del Teensy). Al presionarlo se recalibra,
// igual que escribir "c" en el Monitor Serie.
// LED naranjo de la placa (pin 13) y LED externo (pin 32), con el mismo patrón:
//   parpadeo LENTO (1 por segundo) -> 1) quédate QUIETO (5 s)
//   ENCENDIDO fijo                 -> 2) RELAJA el brazo (3 s)
//   parpadeo RÁPIDO                -> 3) APRIETA (3 s; no aparece con RANGO_FIJO_MYO)
//   3 destellos y se apaga         -> calibración terminada
//   parpadeo MUY rápido sin parar  -> ERROR del modelo (sólo LecturaMOV)
// =====================================================================
const int  PIN_BOTON_CAL   = 2;
const int  PIN_LED_ESTADO  = 13;   // LED de la placa
// LED externo, más visible (hace lo mismo que el de la placa).
// Conexión: pin 32 -> resistencia 220-330 ohm -> pata LARGA del LED;
//           pata CORTA del LED -> GND.
const int  PIN_LED_EXTERNO = 32;
const unsigned long MS_ANTIRREBOTE = 50;

// true una sola vez por cada pulsación (con antirrebote de 50 ms)
bool botonPresionado(unsigned long t) {
  static bool estable = HIGH, ultimaLectura = HIGH;
  static unsigned long tCambio = 0;
  bool lectura = digitalRead(PIN_BOTON_CAL);
  if (lectura != ultimaLectura) { ultimaLectura = lectura; tCambio = t; }
  if (t - tCambio >= MS_ANTIRREBOTE && lectura != estable) {
    estable = lectura;
    if (estable == LOW) return true;     // se acaba de presionar
  }
  return false;
}

void actualizarLed(unsigned long t, bool error) {
  static int faseAnterior = -1;
  static unsigned long tCambio = 0;
  int f = emg.myo.fase;
  if (f != faseAnterior) { faseAnterior = f; tCambio = t; }
  unsigned long dt = t - tCambio;
  bool encendido;
  if (error) {
    encendido = (t / 60) % 2 == 0;
  } else {
    switch (f) {
      case CanalMyoWare::ESTABILIZANDO: encendido = (dt / 500) % 2 == 0; break;
      case CanalMyoWare::CAL_REPOSO:    encendido = true;                break;
      case CanalMyoWare::CAL_MAXIMO:    encendido = (dt / 100) % 2 == 0; break;
      default:                          encendido = dt < 720 && (dt / 120) % 2 == 0; break;
    }
  }
  digitalWrite(PIN_LED_ESTADO,  encendido ? HIGH : LOW);
  digitalWrite(PIN_LED_EXTERNO, encendido ? HIGH : LOW);
}

// =====================================================================
// GESTOS ENTRENADOS  (los números deben coincidir con Entrenamiento.py)
// =====================================================================
const int GESTO_REPOSO   = 0;   // brazo relajado  -> mano abierta
const int GESTO_CERRADA  = 2;   // apretar el puño -> mano cerrada
const int GESTO_GIRO_DER = 4;
const int GESTO_GIRO_IZQ = 5;
const int GESTOS_VALIDOS[] = {GESTO_REPOSO, GESTO_CERRADA, GESTO_GIRO_DER, GESTO_GIRO_IZQ};

// Si esto da error al compilar: estás usando un modelo_ia.h viejo.
// Corre Entrenamiento.py con los 4 gestos y copia el modelo_ia.h nuevo aquí.
static_assert(NUM_CLASES == 4, "modelo_ia.h no es de 4 gestos: vuelve a entrenar");

// ---- Posiciones (edita aquí los ángulos) ----
// Dedos en orden: Pulgar, Índice, Medio, Anular, Meñique
const float DEDOS_REPOSO[5]  = {0, 0, 0, 180, 180};     // mano abierta (pulgar en 0°)
const float DEDOS_CERRADA[5] = {125, 180, 180, 0, 0};   // puño (pulgar en 135°, su máximo)
// Límites físicos de cada servo (grados). Ningún movimiento los sobrepasa,
// para no forzar un dedo contra su tope (eso calienta y puede quemar el servo).
// Orden: pulgar, índice, medio, anular, meñique, muñeca
const float ANGULO_MIN[6] = {0,   0,   0,   0,   0,   0};
const float ANGULO_MAX[6] = {135, 180, 180, 180, 180, 180};   // pulgar: máximo 135°

const float MUNECA_CENTRO = 90;
const float MUNECA_DER    = 180;
const float MUNECA_IZQ    = 0;
// ---- MUÑECA POR ETAPAS ----
// true: cada gesto de giro mueve la muñeca UN paso de PASO_MUNECA grados y
//       la muñeca SE QUEDA ahí (en reposo o con la mano cerrada no se mueve).
//       Posiciones: 0° - 90° - 180°. Parte en 90° (centro).
//       Para ir de 0° a 180° hay que hacer el giro derecho DOS veces:
//       girar -> relajar -> girar otra vez (0° -> 90° -> 180°).
//       Mantener el gesto NO sigue girando: cuenta como un solo paso.
// false: comportamiento anterior (el giro va directo a 0° o 180°).
const bool  MUNECA_POR_ETAPAS = true;
const float PASO_MUNECA       = 90;

// Sólo se usa si MUNECA_POR_ETAPAS = false:
// true  = en reposo y con la mano cerrada la muñeca vuelve a MUNECA_CENTRO
// false = la muñeca se queda en el último giro
const bool CENTRAR_MUNECA_SIN_GIRO = true;


// Orden: 0=Pulgar, 1=Índice, 2=Medio, 3=Anular, 4=Meñique, 5=Muñeca
float posActual[6]   = {0, 0, 180, 0, 180, 90};
float posObjetivo[6] = {0, 0, 180, 0, 180, 90};

void ponerDedos(const float dedos[5]) {
  for (int i = 0; i < 5; i++) posObjetivo[i] = dedos[i];
}

// Último gesto que ya se aplicó a la mano (para no repetir el paso de la
// muñeca mientras se mantiene el mismo gesto)
int gesto_aplicado = 0;

// Aplica a los servos el gesto confirmado por la IA
void aplicarGesto(int gesto) {
  bool esNuevo = (gesto != gesto_aplicado);
  switch (gesto) {
    case GESTO_REPOSO:
      ponerDedos(DEDOS_REPOSO);
      if (!MUNECA_POR_ETAPAS && CENTRAR_MUNECA_SIN_GIRO) posObjetivo[5] = MUNECA_CENTRO;
      break;
    case GESTO_CERRADA:
      ponerDedos(DEDOS_CERRADA);
      if (!MUNECA_POR_ETAPAS && CENTRAR_MUNECA_SIN_GIRO) posObjetivo[5] = MUNECA_CENTRO;
      break;
    case GESTO_GIRO_DER:
      if (!MUNECA_POR_ETAPAS) posObjetivo[5] = MUNECA_DER;
      else if (esNuevo) posObjetivo[5] = fminf(posObjetivo[5] + PASO_MUNECA, MUNECA_DER);
      break;
    case GESTO_GIRO_IZQ:
      if (!MUNECA_POR_ETAPAS) posObjetivo[5] = MUNECA_IZQ;
      else if (esNuevo) posObjetivo[5] = fmaxf(posObjetivo[5] - PASO_MUNECA, MUNECA_IZQ);
      break;
  }
  gesto_aplicado = gesto;
}
const float velocidadSuavizado = 0.08;

// ---- Inmunidad al ruido de los servos ----
// El ruido de los motores entra al sensor ANTES de la envolvente (SIG), así que
// queda en la misma banda que el músculo y no se puede filtrar después.
// Solución por software: no "escuchar" los sensores mientras los servos se mueven.
const bool  PAUSAR_IA_AL_MOVER = true;
const int   MS_PAUSA_EXTRA     = 150;    // ms que se sigue esperando tras llegar
const float TOLERANCIA_LLEGADA = 1.5f;   // grados: a esta distancia se considera "llegó"
// true = al llegar a su posición, el servo deja de recibir pulsos (no consume
// corriente de retención ni mete ruido). Contra: pierde fuerza para sostener.
// Úsalo si el ruido aparece también con la mano QUIETA.
const bool  SOLTAR_SERVOS_AL_LLEGAR = false;
const int   MS_PARA_SOLTAR = 400;        // espera tras llegar antes de soltar

bool servosMoviendo = false;
unsigned long tUltimoMovimiento = 0;
unsigned long tLlegada[6] = {0, 0, 0, 0, 0, 0};
bool servoSuelto[6] = {false, false, false, false, false, false};

bool iaEnPausa() {
  return PAUSAR_IA_AL_MOVER &&
         (servosMoviendo || millis() - tUltimoMovimiento < (unsigned long)MS_PAUSA_EXTRA);
}

// IA y ventana deslizante (20 muestras = 200 ms)
const int TAMANO_VENTANA = 20;
float buffer_emg[TAMANO_VENTANA][2];
float caracteristicas[8];
int indice_lectura = 0;

// Arranque: calibración del MyoWare (5 s quieto, 3 s RELAJADO, 3 s APRIETA).
// Mientras mide el reposo, también se calibra el umbral del genérico.
// Luego se llena la ventana con datos ya calibrados antes de usar la IA.
// Escribe "c" en el Monitor Serie para recalibrar en cualquier momento.
int muestras_post_cal = 0;

// ---- Detector de reposo ----
// Se fuerza REPOSO sin preguntarle a la IA cuando AMBOS sensores están relajados:
//   MyoWare : media de la ventana bajo UMBRAL_REPOSO_MYO_PCT (o 3 veces su ruido de
//             reposo, lo que sea mayor). OJO: no se usa el estado CONTRAE del filtro,
//             porque pide >= 15 % y el giro izquierdo trabaja entre 2 y 20 %.
//   Genérico: bajo su umbral = media_reposo + FACTOR * desviación
// Si la mano se abre sola mientras haces un gesto suave, BAJA estos umbrales;
// si no se abre al relajar, SÚBELOS.
// (Entrenamiento.py y Diagnostico.py usan los mismos valores para limpiar los datos)
const bool  USAR_DETECTOR_REPOSO = true;
const float UMBRAL_REPOSO_MYO_PCT = 2.0f;  // % de la contracción máxima
const float FACTOR_UMBRAL = 4.0f;          // genérico
float calSumaGen = 0, calSuma2Gen = 0;
long  nCalGen = 0;
float umbralGen = 0;
float umbralMyo = UMBRAL_REPOSO_MYO_PCT;

// true = imprime cada 100 ms la señal, el umbral y lo que decide la IA
// (abre el Serial Plotter o el Monitor Serie para verlo)
const bool DEPURAR = true;

// false si modelo_ia.h no tiene exactamente los gestos 0, 2, 4 y 5 (ver setup)
bool modeloValido = true;
unsigned long tUltimoAvisoModelo = 0;

// ---- Rechazo por confianza ----
// La red da una probabilidad (0 a 1) para cada gesto. Si la más alta
// no supera este umbral, la red "duda" y la mano NO cambia de posición.
// Súbelo (0.8-0.9) si hay movimientos falsos; bájalo (0.5-0.6) si la mano
// ignora gestos que sí hiciste. Entrenamiento.py imprime una tabla para elegirlo.
const bool  USAR_RECHAZO      = true;
const float UMBRAL_CONFIANZA  = 0.93f;
const int   GESTO_SIN_DECISION = -1;   // "no estoy seguro": no mover nada

// Filtro de estabilidad
int gesto_anterior = 0;
int contador_estabilidad = 0;
const int CONFIRMACIONES_NECESARIAS = 2;

unsigned long tiempoAnteriorServos = 0;

void avisarModeloInvalido();

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogReadAveraging(4);
  pinMode(PIN_BOTON_CAL, INPUT_PULLUP);   // pulsador a GND
  pinMode(PIN_LED_ESTADO, OUTPUT);
  pinMode(PIN_LED_EXTERNO, OUTPUT);

  BUS_PCA.begin();
  pwm.begin();
  pwm.setOscillatorFrequency(27000000);
  pwm.setPWMFreq(50);

  // Revisa que el modelo tenga EXACTAMENTE los gestos que este sketch sabe mover.
  // Si los números no coinciden (p. ej. un modelo viejo con 0,1,2,3), la mano
  // haría movimientos equivocados: por eso, en ese caso, NO se mueve nada.
  for (int g : GESTOS_VALIDOS) {
    bool esta = false;
    for (int i = 0; i < NUM_CLASES; i++) if (MAPA_CLASES[i] == g) esta = true;
    if (!esta) modeloValido = false;
  }
  if (!modeloValido) avisarModeloInvalido();
}

void avisarModeloInvalido() {
  Serial.print("ERROR: modelo_ia.h tiene los gestos {");
  for (int i = 0; i < NUM_CLASES; i++) {
    Serial.print(MAPA_CLASES[i]);
    if (i < NUM_CLASES - 1) Serial.print(", ");
  }
  Serial.println("} y este sketch espera {0, 2, 4, 5}.");
  Serial.println("       La mano NO se movera. Reentrena con el Entrenamiento.py actual");
  Serial.println("       y copia el modelo_ia.h nuevo a la carpeta LecturaMOV.");
}

// =====================================================================
// CALIBRACIÓN Y DETECTOR DE REPOSO
// =====================================================================
void calibrarReposoGenerico(float v2) {
  calSumaGen += v2;  calSuma2Gen += v2 * v2;  nCalGen++;
}

void terminarCalibracionGenerico() {
  if (nCalGen == 0) return;
  float media = calSumaGen / nCalGen;
  float var = calSuma2Gen / nCalGen - media * media;
  float desv = sqrtf(var > 0 ? var : 0);
  // mínimo 50 % sobre la media, por si el reposo sale muy "plano"
  umbralGen = fmaxf(media + FACTOR_UMBRAL * desv, media * 1.5f);
  // MyoWare: 2 % o 3 veces el ruido del reposo medido en su calibración
  umbralMyo = fmaxf(UMBRAL_REPOSO_MYO_PCT, 3.0f * emg.myo.ruido / emg.myo.rango * 100.0f);
  Serial.print("# Umbral de reposo -> MyoWare: ");  Serial.print(umbralMyo, 1);
  Serial.print(" %   genérico: ");                  Serial.print(umbralGen, 1);
  Serial.println(" mV");
}

void reiniciarCalibracionGenerico() {
  calSumaGen = 0; calSuma2Gen = 0; nCalGen = 0;
}

float mediaVentana(int canal) {
  float s = 0;
  for (int i = 0; i < TAMANO_VENTANA; i++) s += buffer_emg[i][canal];
  return s / TAMANO_VENTANA;
}

// =====================================================================
// 2. EXTRACCIÓN DE CARACTERÍSTICAS
// =====================================================================
void extraerYNormalizar() {
  for (int canal = 0; canal < 2; canal++) {
    float suma = 0, maxi = buffer_emg[0][canal];
    for (int i = 0; i < TAMANO_VENTANA; i++) {
      suma += buffer_emg[i][canal];
      if (buffer_emg[i][canal] > maxi) maxi = buffer_emg[i][canal];
    }
    float media = suma / TAMANO_VENTANA;

    float suma_var = 0;
    for (int i = 0; i < TAMANO_VENTANA; i++) {
      float diff = buffer_emg[i][canal] - media;
      suma_var += diff * diff;
    }
    float std_val = sqrtf(suma_var / TAMANO_VENTANA);
    float pend = buffer_emg[TAMANO_VENTANA - 1][canal] - buffer_emg[0][canal];

    // Escala logarítmica, IDÉNTICA a Entrenamiento.py (log1p = log(1 + x))
    caracteristicas[0 + canal] = log1pf(fmaxf(media, 0));
    caracteristicas[2 + canal] = log1pf(fmaxf(std_val, 0));
    caracteristicas[4 + canal] = log1pf(fmaxf(maxi, 0));
    caracteristicas[6 + canal] = (pend >= 0 ? 1.0f : -1.0f) * log1pf(fabsf(pend));
  }
  for (int j = 0; j < 8; j++) {
    caracteristicas[j] = (caracteristicas[j] - IA_MEDIA[j]) / (IA_STD[j] + 1e-6f);
  }
}

// =====================================================================
// 3. INFERENCIA DE LA RED NEURONAL
// =====================================================================
// Devuelve el gesto y, en 'confianza', su probabilidad (0 a 1).
int predecirGesto(float &confianza) {
  float capa1[16] = {0}, capa2[8] = {0}, salida[NUM_CLASES] = {0};

  for (int i = 0; i < 16; i++) {
    capa1[i] = IA_B1[i];
    for (int j = 0; j < 8; j++) capa1[i] += caracteristicas[j] * IA_W1[j][i];
    if (capa1[i] < 0) capa1[i] = 0;
  }
  for (int i = 0; i < 8; i++) {
    capa2[i] = IA_B2[i];
    for (int j = 0; j < 16; j++) capa2[i] += capa1[j] * IA_W2[j][i];
    if (capa2[i] < 0) capa2[i] = 0;
  }
  for (int i = 0; i < NUM_CLASES; i++) {
    salida[i] = IA_B3[i];
    for (int j = 0; j < 8; j++) salida[i] += capa2[j] * IA_W3[j][i];
  }

  int mejor = 0;
  for (int i = 1; i < NUM_CLASES; i++) {
    if (salida[i] > salida[mejor]) mejor = i;
  }

  // Softmax: convierte los puntajes en probabilidades que suman 1.
  // (Se resta el máximo para que expf no se desborde.)
  float suma = 0;
  for (int i = 0; i < NUM_CLASES; i++) suma += expf(salida[i] - salida[mejor]);
  confianza = 1.0f / suma;              // = prob. del gesto ganador

  return MAPA_CLASES[mejor];
}

// =====================================================================
// 4. BUCLE PRINCIPAL  (NO usar delay() en ningún lado)
// =====================================================================
void recalibrarTodo(const char* origen) {
  Serial.print("# Recalibrando ("); Serial.print(origen); Serial.println(")...");
  emg.myo.recalibrar();
  reiniciarCalibracionGenerico();
  muestras_post_cal = 0;
}

void loop() {
  unsigned long tiempoActual = millis();
  actualizarLed(tiempoActual, !modeloValido);

  // "c" en el Monitor Serie o el PULSADOR -> recalibrar
  if (Serial.available()) {
    char c = Serial.read();
    if (c == 'c' || c == 'C') recalibrarTodo("tecla c");
  }
  if (botonPresionado(tiempoActual)) recalibrarTodo("pulsador");

  // --- TAREA 1: muestreo 1 kHz + filtro; entra cada 10 ms ---
  if (!modeloValido) {                       // modelo equivocado: no mover nada
    if (tiempoActual - tUltimoAvisoModelo > 3000) {
      tUltimoAvisoModelo = tiempoActual;
      avisarModeloInvalido();
    }
    return;
  }

  if (emg.actualizar()) {
    for (int i = 0; i < TAMANO_VENTANA - 1; i++) {
      buffer_emg[i][0] = buffer_emg[i + 1][0];
      buffer_emg[i][1] = buffer_emg[i + 1][1];
    }
    buffer_emg[TAMANO_VENTANA - 1][0] = emg.emg1;
    buffer_emg[TAMANO_VENTANA - 1][1] = emg.emg2;

    if (!emg.myo.listo()) {
      // Calibrando el MyoWare (ver mensajes "#" en el Monitor Serie).
      // Durante su fase de REPOSO se calibra también el genérico.
      if (emg.myo.fase == CanalMyoWare::CAL_REPOSO) calibrarReposoGenerico(emg.emg2);
      muestras_post_cal = 0;
    } else if (muestras_post_cal < TAMANO_VENTANA) {
      if (muestras_post_cal == 0) terminarCalibracionGenerico();
      muestras_post_cal++;                    // llenar la ventana con datos calibrados
    } else if (++indice_lectura >= 10) {      // IA cada 100 ms
      indice_lectura = 0;
      float m1 = mediaVentana(0), m2 = mediaVentana(1);

      // Servos en movimiento -> la señal está contaminada: no decidir nada
      if (iaEnPausa()) {
        if (DEPURAR) {
          Serial.print("MyoWare_pct:"); Serial.print(m1, 1);
          Serial.print(",Generico:");   Serial.print(m2, 1);
          Serial.println(",Pausa_x100:100");
        }
        contador_estabilidad = 0;            // al reanudar, confirmar de nuevo
        gesto_anterior = GESTO_SIN_DECISION;
      } else {   // ---- IA activa (servos quietos) ----
      bool relajado = USAR_DETECTOR_REPOSO && m1 < umbralMyo && m2 < umbralGen;

      extraerYNormalizar();
      float confianza = 0;
      int gesto_ia = predecirGesto(confianza);
      bool dudosa = USAR_RECHAZO && confianza < UMBRAL_CONFIANZA;

      // Prioridad: 1) brazo relajado -> reposo  2) IA dudosa -> no mover  3) IA
      int gesto_detectado = relajado ? GESTO_REPOSO
                          : dudosa   ? GESTO_SIN_DECISION
                          : gesto_ia;

      if (DEPURAR) {
        // Formato "nombre:valor" -> el Serial Plotter dibuja cada curva
        Serial.print("MyoWare_pct:");   Serial.print(m1, 1);
        Serial.print(",MyoUmbralOn:");  Serial.print(emg.myo.umbralOn, 1);
        Serial.print(",MyoUmbralOff:"); Serial.print(emg.myo.umbralOff, 1);
        Serial.print(",UmbralMyo:");    Serial.print(umbralMyo, 1);
        Serial.print(",Generico:");     Serial.print(m2, 1);
        Serial.print(",UmbralGen:");    Serial.print(umbralGen, 1);
        Serial.print(",IA_x100:");   Serial.print(gesto_ia * 100);
        Serial.print(",Confianza_x100:"); Serial.print(confianza * 100, 0);
        Serial.print(",UmbralConf_x100:"); Serial.print(UMBRAL_CONFIANZA * 100, 0);
        Serial.print(",Final_x100:");Serial.print(gesto_detectado * 100);
        Serial.println(",Pausa_x100:0");
      }

      if (gesto_detectado == GESTO_SIN_DECISION) {
        // La duda corta la racha: el siguiente gesto debe confirmarse de nuevo
        contador_estabilidad = 0;
        gesto_anterior = GESTO_SIN_DECISION;
      } else if (gesto_detectado == gesto_anterior) {
        contador_estabilidad++;
      } else {
        contador_estabilidad = 1;
        gesto_anterior = gesto_detectado;
      }

      if (gesto_detectado != GESTO_SIN_DECISION &&
          contador_estabilidad >= CONFIRMACIONES_NECESARIAS) {
        if (!DEPURAR) {
          Serial.print("Gesto confirmado: ");
          Serial.println(gesto_detectado);
        }

        aplicarGesto(gesto_detectado);
      }
      }  // fin de "IA activa"
    }
  }

  // --- TAREA 2: servos cada 20 ms ---
  if (tiempoActual - tiempoAnteriorServos >= 20) {
    tiempoAnteriorServos = tiempoActual;
    bool algunoSeMueve = false;
    for (int i = 0; i < 6; i++) {
      float dif = posObjetivo[i] - posActual[i];
      if (fabsf(dif) > TOLERANCIA_LLEGADA) {
        posActual[i] += dif * velocidadSuavizado;
        algunoSeMueve = true;
        tLlegada[i] = tiempoActual;
        servoSuelto[i] = false;
      } else {
        posActual[i] = posObjetivo[i];        // llegó: fijar exacto
      }

      if (SOLTAR_SERVOS_AL_LLEGAR && posActual[i] == posObjetivo[i] &&
          tiempoActual - tLlegada[i] > (unsigned long)MS_PARA_SOLTAR) {
        if (!servoSuelto[i]) {
          pwm.setPWM(i, 0, 4096);             // 4096 = salida apagada (sin pulsos)
          servoSuelto[i] = true;
        }
      } else {
        float ang = constrain(posActual[i], ANGULO_MIN[i], ANGULO_MAX[i]);
        int pulso = map(lroundf(ang), 0, 180, SERVOMIN, SERVOMAX);
        pwm.setPWM(i, 0, pulso);
      }
    }
    if (algunoSeMueve) tUltimoMovimiento = tiempoActual;
    servosMoviendo = algunoSeMueve;
  }
}
