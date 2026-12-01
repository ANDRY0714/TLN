"""
event_detector.py
=================
Detector de eventos futbolísticos a partir del estado
producido por tracker_engine.py.

Eventos actuales:
- POSESION_INICIAL
- PASE
- CAMBIO_POSESION
- BALON_LIBRE

No modifica el motor de tracking.

Tiempos: se usa el tiempo del VIDEO (segundos) que pasa main.py, no el reloj
del sistema; el analisis va mas lento que el video y con el reloj los
enfriamientos no correspondian a lo que se ve.

Balon en el aire: en un pase el balon esta unos instantes lejos de todos los
jugadores y el tracker suelta la posesion. Antes eso producia
BALON_LIBRE + POSESION_INICIAL en vez de PASE. Ahora se recuerda al ultimo
poseedor durante MEMORIA_POSESION_S y solo se avisa BALON_LIBRE si el balon
sigue sin dueno mas de BALON_LIBRE_MIN_S.
"""

import time

from tracker_engine import EQUIPO_A, EQUIPO_B

BALON_LIBRE_MIN_S = 1.0     # sin dueno al menos esto para avisar "balon libre"
MEMORIA_POSESION_S = 3.0    # el ultimo poseedor cuenta para PASE / CAMBIO hasta aqui


class DetectorEventos:
    """
    Convierte cambios en el estado del tracking en eventos futbolísticos.

    Arquitectura:

        tracker_engine
              ↓
          estado{}
              ↓
        DetectorEventos
              ↓
            evento
    """

    def __init__(self):
        # Estado anterior
        self.ultimo_id_posesion = None
        self.ultima_etiqueta = None
        self.ultimo_equipo = 0

        # Para evitar eventos duplicados: instante del ultimo evento de cada tipo
        self.t_ultimo_por_tipo = {}
        self.t = 0.0                    # tiempo actual (video)
        self.t_ultima_posesion = None   # ultimo instante con un jugador en posesion
        self.t_sin_posesion = None      # desde cuando el balon no tiene dueno
        self.aviso_balon_libre = False  # ya se aviso este periodo sin dueno

        # Tiempo mínimo entre eventos iguales
        self.cooldowns = {
            "PASE": 1.2,
            "CAMBIO_POSESION": 1.5,
            "POSESION_INICIAL": 2.0,
            "BALON_LIBRE": 2.0,
        }

    # =========================================================
    # EQUIPO
    # =========================================================

    def _nombre_equipo(self, equipo):
        if equipo == EQUIPO_A:
            return "rojo"

        if equipo == EQUIPO_B:
            return "azul"

        return None

    # =========================================================
    # COOLDOWN
    # =========================================================

    def _puede_generar(self, tipo):
        t_previo = self.t_ultimo_por_tipo.get(tipo)
        cooldown = self.cooldowns.get(tipo, 1.0)
        return t_previo is None or self.t - t_previo >= cooldown

    def _registrar_evento(self, tipo):
        self.t_ultimo_por_tipo[tipo] = self.t

    # =========================================================
    # EVENTO
    # =========================================================

    def _crear_evento(
        self,
        tipo,
        equipo=None,
        jugador=None,
        jugador_anterior=None,
        equipo_anterior=None,
        zona=None,
    ):
        return {
            "tipo": tipo,
            "equipo": equipo,
            "jugador": jugador,
            "jugador_anterior": jugador_anterior,
            "equipo_anterior": equipo_anterior,
            "zona": zona,
            "timestamp": time.time(),
            "t_video": self.t,
        }

    # =========================================================
    # PROCESAMIENTO PRINCIPAL
    # =========================================================

    def procesar(self, estado, t=None):
        """
        Recibe el diccionario producido por MotorTracking._estado() y el
        tiempo del video en segundos (t). Devuelve un evento o None.
        """

        if not estado:
            return None
        self.t = time.time() if t is None else float(t)

        # En primeros planos, repeticiones o planos de grada no hay juego
        # que analizar: no generamos eventos de posesion.
        if estado.get("juego_activo") is False:
            return None

        # Si hace mucho que nadie tiene el balon (o la camara no mostraba el
        # juego) se olvida al ultimo poseedor: la siguiente posesion es nueva.
        if (
            self.ultimo_id_posesion is not None
            and self.t_ultima_posesion is not None
            and self.t - self.t_ultima_posesion > MEMORIA_POSESION_S
        ):
            self.ultimo_id_posesion = None
            self.ultimo_equipo = 0

        # Para detectar cambios usamos el id interno estable (uid); el id
        # visible puede cambiar cuando se reconoce el dorsal y eso generaria
        # pases falsos.
        id_actual = estado.get("uid_posesion", estado.get("id_posesion"))
        etiqueta_actual = estado.get("id_posesion")
        equipo_actual = estado.get("eq_posesion", 0)
        zona = estado.get("zona", "SIN ACCION")

        # -----------------------------------------------------
        # CASO 1: NO HAY JUGADOR CON EL BALON
        # -----------------------------------------------------

        if id_actual is None or equipo_actual not in (EQUIPO_A, EQUIPO_B):

            if self.t_sin_posesion is None:
                self.t_sin_posesion = self.t
                self.aviso_balon_libre = False

            # Solo informamos de balón libre si antes sí había posesión y el
            # balón lleva un rato sin dueño (no un pase en el aire). El último
            # poseedor se sigue recordando: si lo recoge un compañero es PASE.
            if (
                self.ultimo_id_posesion is not None
                and not self.aviso_balon_libre
                and self.t - self.t_sin_posesion >= BALON_LIBRE_MIN_S
                and self._puede_generar("BALON_LIBRE")
            ):
                evento = self._crear_evento(
                    tipo="BALON_LIBRE",
                    equipo=None,
                    jugador=None,
                    jugador_anterior=self.ultima_etiqueta,
                    equipo_anterior=self.ultimo_equipo,
                    zona=zona,
                )

                self._registrar_evento("BALON_LIBRE")
                self.aviso_balon_libre = True

                return evento

            return None

        self.t_sin_posesion = None
        self.t_ultima_posesion = self.t

        # -----------------------------------------------------
        # CASO 2: PRIMERA POSESION DETECTADA
        # -----------------------------------------------------

        if self.ultimo_id_posesion is None:

            self.ultimo_id_posesion = id_actual
            self.ultima_etiqueta = etiqueta_actual
            self.ultimo_equipo = equipo_actual

            if self._puede_generar("POSESION_INICIAL"):

                evento = self._crear_evento(
                    tipo="POSESION_INICIAL",
                    equipo=equipo_actual,
                    jugador=etiqueta_actual,
                    zona=zona,
                )

                self._registrar_evento("POSESION_INICIAL")

                return evento

            return None

        # -----------------------------------------------------
        # CASO 3: SIGUE EL MISMO JUGADOR
        # -----------------------------------------------------

        if id_actual == self.ultimo_id_posesion:
            # mismo jugador; actualizamos su etiqueta por si ya se leyo el dorsal
            self.ultima_etiqueta = etiqueta_actual
            return None

        # -----------------------------------------------------
        # A PARTIR DE AQUÍ CAMBIO EL JUGADOR
        # -----------------------------------------------------

        jugador_anterior = self.ultima_etiqueta
        equipo_anterior = self.ultimo_equipo

        # Actualizamos inmediatamente el estado
        self.ultimo_id_posesion = id_actual
        self.ultima_etiqueta = etiqueta_actual
        self.ultimo_equipo = equipo_actual

        # -----------------------------------------------------
        # CASO 4: CAMBIO ENTRE JUGADORES DEL MISMO EQUIPO
        # → POSIBLE PASE
        # -----------------------------------------------------

        if (
            equipo_anterior in (EQUIPO_A, EQUIPO_B)
            and equipo_actual == equipo_anterior
        ):

            if not self._puede_generar("PASE"):
                return None

            evento = self._crear_evento(
                tipo="PASE",
                equipo=equipo_actual,
                jugador=etiqueta_actual,
                jugador_anterior=jugador_anterior,
                equipo_anterior=equipo_anterior,
                zona=zona,
            )

            self._registrar_evento("PASE")

            return evento

        # -----------------------------------------------------
        # CASO 5: CAMBIO ENTRE EQUIPOS
        # → CAMBIO DE POSESION
        # -----------------------------------------------------

        if (
            equipo_anterior in (EQUIPO_A, EQUIPO_B)
            and equipo_actual in (EQUIPO_A, EQUIPO_B)
            and equipo_actual != equipo_anterior
        ):

            if not self._puede_generar("CAMBIO_POSESION"):
                return None

            evento = self._crear_evento(
                tipo="CAMBIO_POSESION",
                equipo=equipo_actual,
                jugador=etiqueta_actual,
                jugador_anterior=jugador_anterior,
                equipo_anterior=equipo_anterior,
                zona=zona,
            )

            self._registrar_evento("CAMBIO_POSESION")

            return evento

        return None

    # =========================================================
    # REINICIO
    # =========================================================

    def reset(self):
        """
        Reinicia el estado cuando se abre/reinicia un video.
        """

        self.ultimo_id_posesion = None
        self.ultima_etiqueta = None
        self.ultimo_equipo = 0

        self.t_ultimo_por_tipo = {}
        self.t = 0.0
        self.t_ultima_posesion = None
        self.t_sin_posesion = None
        self.aviso_balon_libre = False