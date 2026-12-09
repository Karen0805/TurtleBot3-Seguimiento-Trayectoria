#!/usr/bin/env python3
"""Validacion cinematica del TurtleBot3 Burger con ROS 2 y /odom."""
import csv
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

R = 0.033
L = 0.160
DT = 0.05
PRUEBAS = [
    ('Reposo', 0.0, 0.0, 5.0),
    ('Linea recta', 0.1, 0.0, 5.0),
    ('Giro sobre su eje', 0.0, 0.5, 4.0),
    ('Movimiento curvilineo', 0.1, 0.4, 6.0),
]


def normalizar_angulo(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y),
                      1 - 2 * (q.y * q.y + q.z * q.z))


def cinematica_directa(wr, wl):
    return R * (wr + wl) / 2, R * (wr - wl) / L


def cinematica_inversa(v, w):
    return (v + L * w / 2) / R, (v - L * w / 2) / R


def uniciclo(v, w, t):
    if abs(w) < 1e-10:
        return v * t, 0.0, 0.0
    return v / w * math.sin(w * t), v / w * (1 - math.cos(w * t)), w * t


class Validador(Node):
    def __init__(self):
        super().__init__('validacion_cinematica')
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.sub = self.create_subscription(Odometry, '/odom', self.odom_cb, 10)
        self.pose = None
        self.ultima_odom = None
        self.resultados = []
        self.trayectorias = {}

    def odom_cb(self, msg):
        p = msg.pose.pose.position
        self.pose = (p.x, p.y, yaw(msg.pose.pose.orientation))
        self.ultima_odom = time.monotonic()

    def comando(self, v=0.0, w=0.0):
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.pub.publish(msg)

    def esperar_odom(self, timeout=10.0):
        inicio = time.monotonic()
        while rclpy.ok() and time.monotonic() - inicio < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.ultima_odom is not None and time.monotonic() - self.ultima_odom < 0.5:
                return True
        return False

    def ejecutar(self, nombre, v, w, duracion):
        print('\n' + '=' * 55 + '\n' + nombre)
        self.comando()
        for _ in range(10):
            rclpy.spin_once(self, timeout_sec=0.05)
        if not self.esperar_odom():
            raise RuntimeError('No se reciben datos recientes de /odom')
        x0, y0, a0 = self.pose
        wr, wl = cinematica_inversa(v, w)
        vc, wc = cinematica_directa(wr, wl)
        print(f'Ruedas: derecha={wr:.4f}, izquierda={wl:.4f} rad/s')
        print(f'Cinematica directa: v={vc:.4f} m/s, w={wc:.4f} rad/s')
        muestras = [(0.0, x0, y0, a0)]
        inicio = time.monotonic()
        siguiente = inicio
        try:
            while rclpy.ok():
                ahora = time.monotonic()
                if ahora - inicio >= duracion:
                    break
                if ahora >= siguiente:
                    self.comando(v, w)
                    siguiente += DT
                rclpy.spin_once(self, timeout_sec=min(0.01, max(0.0, siguiente - time.monotonic())))
                if self.pose is not None:
                    muestras.append((time.monotonic() - inicio, *self.pose))
        finally:
            self.comando()
        tiempo_comando = time.monotonic() - inicio
        # Esperar una odometria reciente tras la orden de parada.
        fin_espera = time.monotonic() + 0.6
        while time.monotonic() < fin_espera:
            self.comando()
            rclpy.spin_once(self, timeout_sec=0.05)
        if not self.esperar_odom():
            raise RuntimeError('No se pudo leer la odometria final')
        xf, yf, af = self.pose
        dx, dy = xf - x0, yf - y0
        xm = math.cos(a0) * dx + math.sin(a0) * dy
        ym = -math.sin(a0) * dx + math.cos(a0) * dy
        am = normalizar_angulo(af - a0)
        xt, yt, at = uniciclo(v, w, tiempo_comando)
        ex, ey = abs(xt - xm), abs(yt - ym)
        ea = abs(normalizar_angulo(at - am))
        ep = math.hypot(ex, ey)
        print(f'Tiempo de comando: {tiempo_comando:.3f} s')
        print(f'Teorico: x={xt:.4f}, y={yt:.4f}, theta={at:.4f}')
        print(f'Odometria: x={xm:.4f}, y={ym:.4f}, theta={am:.4f}')
        print(f'Errores: x={ex:.5f} m, y={ey:.5f} m, theta={ea:.5f} rad, posicion={ep:.5f} m')
        self.resultados.append({
            'Prueba': nombre, 'v_m_s': v, 'omega_rad_s': w,
            'tiempo_comando_s': tiempo_comando,
            'x_teorico_m': xt, 'y_teorico_m': yt, 'theta_teorico_rad': at,
            'x_odom_m': xm, 'y_odom_m': ym, 'theta_odom_rad': am,
            'error_x_m': ex, 'error_y_m': ey,
            'error_theta_rad': ea, 'error_posicion_m': ep,
        })
        xr, yr = [], []
        for _, x, y, _ in muestras:
            dx, dy = x - x0, y - y0
            xr.append(math.cos(a0) * dx + math.sin(a0) * dy)
            yr.append(-math.sin(a0) * dx + math.cos(a0) * dy)
        xr.append(xm)
        yr.append(ym)
        self.trayectorias[nombre] = (xr, yr, xt, yt)

    def guardar(self):
        if not self.resultados:
            return
        with open('resultados_cinematica.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.resultados[0].keys())
            writer.writeheader()
            writer.writerows(self.resultados)
        plt.figure(figsize=(9, 7))
        for nombre, (xs, ys, xt, yt) in self.trayectorias.items():
            plt.plot(xs, ys, label=nombre)
            plt.scatter([xt], [yt], marker='x', s=75)
        plt.axis('equal')
        plt.xlabel('Posicion X relativa [m]')
        plt.ylabel('Posicion Y relativa [m]')
        plt.title('Trayectorias de odometria y puntos finales teoricos')
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig('trayectorias_cinematica.png', dpi=200)
        plt.close()
        plt.figure(figsize=(9, 5))
        plt.bar([r['Prueba'] for r in self.resultados],
                [r['error_posicion_m'] for r in self.resultados])
        plt.ylabel('Error de posicion [m]')
        plt.title('Diferencia entre modelo ideal y odometria')
        plt.xticks(rotation=15)
        plt.grid(axis='y')
        plt.tight_layout()
        plt.savefig('errores_cinematica.png', dpi=200)
        plt.close()
        print('\nArchivos: resultados_cinematica.csv, trayectorias_cinematica.png, errores_cinematica.png')


def main():
    rclpy.init()
    nodo = Validador()
    try:
        if not nodo.esperar_odom():
            print('ERROR: No se reciben mensajes de /odom')
            return
        for nombre, v, w, duracion in PRUEBAS:
            nodo.ejecutar(nombre, v, w, duracion)
            for _ in range(20):
                nodo.comando()
                rclpy.spin_once(nodo, timeout_sec=0.05)
    except KeyboardInterrupt:
        print('\nPruebas interrumpidas')
    except Exception as exc:
        print(f'ERROR: {exc}')
    finally:
        nodo.comando()
        rclpy.spin_once(nodo, timeout_sec=0.1)
        nodo.guardar()
        nodo.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
