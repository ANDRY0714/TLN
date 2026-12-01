"""
jugada_final.py
===============
Eventos de la jugada del gol de la final (final.mp4).

Para este video el sistema no usa el detector generico de posesion / pases
(event_detector.py), que con planos cerrados y jugadores amontonados daba
nombres de jugadores que no salian en el plano. En su lugar se usa el guion de
la jugada, anclado al TIEMPO DEL VIDEO (no al reloj): cada evento sale cuando
el video llega a ese instante, vaya el analisis a 11 fps o a 30 fps.

La jugada (tiempo en segundos del video):
    0.2   Lamine Yamal tiene el balon cerca del area
    1.6   pase atras de Lamine Yamal para Pedro Porro
    5.7   Pedro Porro llega y centra
   12.2   Nahuel Molina empuja a Nico Williams
   14.0   Nico Williams, de cabeza, la baja atras para Ferran Torres
   16.8   Ferran Torres llega rapido
   18.9   remate de Ferran Torres
   19.6   Senesi, Emiliano Martinez y Otamendi intentan evitarlo
   20.3   GOL en la escuadra (tiempo anadido)  -> grito de gol + narracion
   23.2   celebracion

Locutor: encadena las frases y el grito de gol sin que se pisen (la voz de
voz.py guarda una sola frase pendiente y en Windows winsound solo reproduce un
sonido a la vez). El GOL corta lo que se este diciendo.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from collections import deque

from tracker_engine import EQUIPO_A, EQUIPO_B
from voz import EVENTO, URGENTE

DIR = os.path.dirname(os.path.abspath(__file__))
GRITO_WAV = os.path.join(DIR, "sonidos", "grito_gol.wav")
GRITO_MP3 = os.path.join(DIR, "Grito de gol.mp3")
# Frases ya grabadas con la voz del narrador de referencia (XTTS-v2, generadas
# offline): voces/narrador/<segundo del evento>.wav, p. ej. 020.3.wav. Si una
# frase no tiene grabacion, la dice Piper.
DIR_NARRADOR = os.path.join(DIR, "voces", "narrador")

# Videos a los que se aplica el guion (nombre de archivo, sin importar mayusculas)
VIDEOS_CON_GUION = ("final.mp4",)

# Tipos nuevos de evento para el panel: (titulo, color)
TIPOS_JUGADA = {
    "CENTRO": ("CENTRO", "#22D3EE"),
    "FALTA": ("EMPUJON EN EL AREA", "#F87171"),
    "CABEZAZO": ("CABEZAZO", "#34D399"),
    "LLEGADA": ("LLEGADA AL AREA", "#FBBF24"),
    "REMATE": ("REMATE", "#FB923C"),
    "DEFENSA": ("INTENTO DEFENSIVO", "#93C5FD"),
}

ESP, ARG = EQUIPO_A, EQUIPO_B

# t: segundo del video. texto: panel. voz: lo que se dice (None = solo panel).
# balon: linea "Balon" del panel.
JUGADA = [
    dict(t=0.2, tipo="POSESION_INICIAL", equipo=ESP, jugador="Lamine Yamal",
         texto="Tiempo añadido. Lamine Yamal (ESP, #19) tiene el balón cerca del "
               "área argentina, rodeado de defensores albicelestes.",
         voz="Tiempo añadido. La tiene Lamine Yamal, rodeado de argentinos.",
         balon="En los pies de Lamine Yamal, cerca del área."),
    dict(t=1.6, tipo="PASE", equipo=ESP, jugador="Pedro Porro",
         jugador_ant="Lamine Yamal",
         texto="Lamine Yamal (ESP) no encuentra hueco y da el pase atrás para la "
               "llegada de Pedro Porro (ESP).",
         voz="Lamine Yamal la toca hacia atrás... ¡para la llegada de Pedro Porro!",
         balon="Rueda hacia atrás, buscando a Pedro Porro."),
    dict(t=5.7, tipo="CENTRO", equipo=ESP, jugador="Pedro Porro",
         texto="Pedro Porro (ESP) llega a la carrera y pone el centro al área.",
         voz="¡Llega Pedro Porro y centra!",
         balon="En el aire, camino del área argentina."),
    dict(t=12.2, tipo="FALTA", equipo=ARG, jugador="Nahuel Molina",
         texto="Nahuel Molina (ARG) empuja a Nico Williams (ESP) dentro del área, "
               "pero el español aguanta.",
         voz="¡Molina empuja a Nico Williams!",
         balon="Cae en el área, entre Nico Williams y Nahuel Molina."),
    dict(t=14.0, tipo="CABEZAZO", equipo=ESP, jugador="Nico Williams",
         texto="Nico Williams (ESP) gana el salto y, de cabeza, manda el balón "
               "atrás para su compañero Ferran Torres (ESP).",
         voz="¡Aguanta Nico Williams y de cabeza la deja atrás, para Ferran Torres!",
         balon="Sale del área hacia atrás, hacia Ferran Torres."),
    dict(t=16.8, tipo="LLEGADA", equipo=ESP, jugador="Ferran Torres",
         texto="Ferran Torres (ESP) llega rápido a la pelota.",
         voz="¡Llega Ferran Torres a toda velocidad!",
         balon="Botando hacia Ferran Torres."),
    dict(t=18.9, tipo="REMATE", equipo=ESP, jugador="Ferran Torres",
         texto="¡Remate de Ferran Torres (ESP), de primera!",
         voz="¡Remata!",
         balon="Disparo de Ferran Torres hacia la portería."),
    dict(t=19.6, tipo="DEFENSA", equipo=ARG, jugador="Emiliano Martínez",
         texto="Marcos Senesi, Emiliano Martínez y Nicolás Otamendi (ARG) se "
               "lanzan para intentar parar el disparo.",
         voz=None,
         balon="Directo a la escuadra."),
    dict(t=20.3, tipo="GOL", equipo=ESP, jugador="Ferran Torres",
         texto="¡GOL DE ESPAÑA! Ferran Torres (ESP) la clava en la escuadra en el "
               "tiempo añadido. Senesi, Emiliano Martínez y Otamendi no pudieron "
               "evitarlo.",
         voz="¡Gol de Ferran Torres! ¡La clavó en la escuadra! Ni Senesi, ni el "
             "Dibu Martínez, ni Otamendi pudieron evitarlo. ¡España marca en el "
             "tiempo añadido! España 1, Argentina 0.",
         balon="¡Dentro! En la escuadra."),
    dict(t=23.2, tipo="CELEBRACION", equipo=ESP, jugador="Ferran Torres",
         texto="Ferran Torres (ESP) corre a celebrarlo y sus compañeros van tras él.",
         voz="¡Ferran Torres corre a celebrarlo con sus compañeros!",
         balon="Juego detenido: celebración de España."),
    dict(t=27.0, tipo="CELEBRACION", equipo=ESP, jugador="Nico Williams",
         texto="Nico Williams (ESP), el del cabezazo, se suma a la celebración.",
         voz="¡Nico Williams, el del cabezazo, se suma a la fiesta!",
         balon="Juego detenido: celebración de España."),
    dict(t=31.0, tipo="CELEBRACION", equipo=ESP, jugador="Ferran Torres",
         texto="España se adelanta en el tiempo añadido de la final: España 1 - 0 "
               "Argentina.",
         voz="¡España se adelanta en el tiempo añadido de la final!",
         balon="Juego detenido: celebración de España."),
]


def tiene_guion(ruta_video):
    return bool(ruta_video) and os.path.basename(ruta_video).lower() in VIDEOS_CON_GUION


class GuionJugada:
    """Devuelve los eventos de la jugada a medida que avanza el video."""

    def __init__(self, jugada=JUGADA):
        self.jugada = sorted(jugada, key=lambda e: e["t"])
        self.reset()

    def reset(self):
        self._i = 0

    def procesar(self, t_video):
        eventos = []
        while self._i < len(self.jugada) and self.jugada[self._i]["t"] <= t_video:
            ev = dict(self.jugada[self._i])
            ev["guion"] = True
            ev["t_video"] = ev["t"]
            ev["timestamp"] = time.time()
            eventos.append(ev)
            self._i += 1
        return eventos


# ---------------- grito de gol ----------------

def _ruta_grito():
    """WAV del grito (winsound / paplay no leen mp3). Si solo esta el mp3, se convierte."""
    if os.path.exists(GRITO_WAV):
        return GRITO_WAV
    if not os.path.exists(GRITO_MP3):
        return None
    destino = os.path.join(tempfile.gettempdir(), "tln_grito_gol.wav")
    if os.path.exists(destino):
        return destino
    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None
    try:
        subprocess.run([exe, "-v", "error", "-y", "-i", GRITO_MP3, "-ac", "2", "-ar",
                        "44100", "-c:a", "pcm_s16le", destino], check=True, timeout=60)
        return destino
    except Exception:
        return None


class _Sonido:
    """Reproduce un WAV sin bloquear y sabe si sigue sonando."""

    def __init__(self, ruta):
        self.ruta = ruta
        self.duracion = 0.0
        self._fin = 0.0
        self._proc = None
        self._cmd = None
        if ruta:
            with wave.open(ruta, "rb") as w:
                self.duracion = w.getnframes() / w.getframerate()
            if sys.platform == "darwin":
                self._cmd = ["afplay"]
            elif sys.platform != "win32":
                for cmd in (["paplay"], ["pw-play"], ["aplay", "-q"]):
                    if shutil.which(cmd[0]):
                        self._cmd = cmd
                        break

    def disponible(self):
        return bool(self.ruta) and (sys.platform == "win32" or self._cmd is not None)

    def reproducir(self):
        if not self.disponible():
            return
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(self.ruta, winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            self._proc = subprocess.Popen(self._cmd + [self.ruta], stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL)
        self._fin = time.time() + self.duracion

    def sonando(self):
        if self._proc is not None:
            return self._proc.poll() is None
        return time.time() < self._fin

    def parar(self):
        if self._proc is not None:
            self._proc.kill()
            self._proc = None
        elif sys.platform == "win32" and self.sonando():
            import winsound
            winsound.PlaySound(None, 0)
        self._fin = 0.0


# ---------------- locutor ----------------

CADUCA_S = 12.0     # una frase que espera mas que esto ya no corresponde a lo que se ve


class Locutor:
    """Cola en orden de frases y sonidos sobre VozNarrador. Llamar a tick() en cada frame."""

    def __init__(self, voz):
        self.voz = voz
        self.grito = _Sonido(_ruta_grito())
        self._actual = None         # grabacion que esta sonando
        self._cola = deque()        # (tipo, contenido, prioridad, t_encolado, caduca)

    def _frase(self, evento, prioridad, caduca):
        """La grabacion del narrador si existe; si no, el texto para Piper."""
        ruta = os.path.join(DIR_NARRADOR, f"{evento['t']:05.1f}.wav")
        if os.path.exists(ruta):
            son = _Sonido(ruta)
            if son.disponible():
                return ("sonido", son, prioridad, time.time(), caduca)
        return ("frase", evento["voz"], prioridad, time.time(), caduca)

    def anunciar(self, evento):
        if evento.get("tipo") == "GOL":
            # el gol corta lo que suene y va primero: grito y luego la narracion
            self._cola.clear()
            self.voz.callar()
            self.grito.parar()
            if self._actual is not None:
                self._actual.parar()
            if self.grito.disponible():
                self._cola.append(("sonido", self.grito, URGENTE, time.time(), None))
            if evento.get("voz"):
                self._cola.append(self._frase(evento, URGENTE, None))
        elif evento.get("voz"):
            self._cola.append(self._frase(evento, EVENTO, CADUCA_S))
        self.tick()

    def _sonando(self):
        return self.grito.sonando() or (self._actual is not None and self._actual.sonando())

    def tick(self):
        if not self._cola or self.voz.ocupada() or self._sonando():
            return
        while self._cola:
            tipo, cont, prio, t0, caduca = self._cola.popleft()
            if caduca is not None and time.time() - t0 > caduca:
                continue
            if not self.voz.activa:
                continue
            if tipo == "sonido":
                cont.reproducir()
                self._actual = cont
            else:
                self.voz.decir(cont, prio)
            return

    def ocupado(self):
        return bool(self._cola) or self.voz.ocupada() or self._sonando()

    def callar(self):
        self._cola.clear()
        self.voz.callar()
        self.grito.parar()
        if self._actual is not None:
            self._actual.parar()
            self._actual = None

    def cerrar(self):
        self.callar()
