"""Учебный 3D-симулятор конвейера на PyBullet.

Код получает изображения виртуальных камер как массивы NumPy, но не отображает
и не анализирует их. Распознавания, сегментации и рисования рамок здесь нет.
"""

from __future__ import annotations

import random
import time
import tkinter as tk

import numpy as np
import pybullet as p

from vision import process_scan_frame


DEFECT_CONDITIONS = (
    "open",
    "missing_label",
    "crushed",
    "punctured",
    "missing_tape",
    "torn_tape",
    "dented",
)


class CameraPreview:
    """Показать три RGB-кадра средствами стандартного Tkinter."""

    def __init__(self, scale: int = 2) -> None:
        self.scale = max(1, scale)
        self.closed = False
        self.root = tk.Tk()
        self.root.title("Conveyor cameras (Q - exit)")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self._request_close)
        self.root.bind("<KeyPress-q>", self._request_close)
        self.root.bind("<KeyPress-Q>", self._request_close)

        titles = ("Общий вид", "Сканирующая камера", "У конца сверху")
        self.image_labels: list[tk.Label] = []
        self._images: list[tk.PhotoImage | None] = [None, None, None]

        for column, title in enumerate(titles):
            panel = tk.Frame(self.root, padx=3, pady=3)
            panel.grid(row=0, column=column)
            tk.Label(panel, text=title, font=("Segoe UI", 10, "bold")).pack()
            image_label = tk.Label(panel, bg="black")
            image_label.pack()
            self.image_labels.append(image_label)

        tk.Label(
            self.root,
            text="Нажмите Q для выхода",
            font=("Segoe UI", 9),
            pady=4,
        ).grid(row=1, column=0, columnspan=3)
        self.root.update_idletasks()
        self.root.update()

    def _request_close(self, _event: object | None = None) -> None:
        self.closed = True

    @staticmethod
    def _rgb_to_ppm(frame: np.ndarray) -> bytes:
        """Упаковать RGB-массив в поддерживаемый Tkinter формат PPM."""
        height, width, _ = frame.shape
        header = f"P6\n{width} {height}\n255\n".encode("ascii")
        return header + np.ascontiguousarray(frame).tobytes()

    def update(self, frames: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        """Обновить все три панели предпросмотра."""
        if self.closed:
            return

        try:
            for index, (label, frame) in enumerate(zip(self.image_labels, frames)):
                image = tk.PhotoImage(data=self._rgb_to_ppm(frame), format="PPM")
                if self.scale > 1:
                    image = image.zoom(self.scale, self.scale)
                label.configure(image=image)
                # Tkinter удаляет изображение без сохранённой Python-ссылки.
                self._images[index] = image

            self.root.update_idletasks()
            self.root.update()
        except tk.TclError:
            self.closed = True

    def close(self) -> None:
        """Закрыть окно предпросмотра, если оно ещё существует."""
        if not self.closed:
            self.closed = True
        try:
            self.root.destroy()
        except tk.TclError:
            pass


class ConveyorSimulation:
    """Сцена PyBullet с конвейером, центральной линией коробок и тремя камерами."""

    def __init__(
        self,
        seed: int | None = None,
        camera_width: int = 200,
        camera_height: int = 150,
        box_spacing: float = 1.4,
    ) -> None:
        self.client_id = p.connect(p.GUI)
        if self.client_id < 0:
            raise RuntimeError("Не удалось запустить PyBullet в GUI-режиме.")
        if camera_width <= 0 or camera_height <= 0:
            p.disconnect(self.client_id)
            raise ValueError("Размеры кадров камер должны быть положительными.")
        if box_spacing <= 0.0:
            p.disconnect(self.client_id)
            raise ValueError("Расстояние между центрами коробок должно быть положительным.")

        self.random = random.Random(seed)
        self.frame_width = camera_width
        self.frame_height = camera_height
        # 120 Гц достаточно для устойчивых столкновений коробок и заметно легче
        # для процессора, чем прежние 240 физических подшагов в секунду.
        self.time_step = 1.0 / 120.0
        self.simulation_time = 0.0
        self._physics_accumulator = 0.0
        self._last_wall_time = time.perf_counter()

        # Геометрия конвейера. Все размеры указаны в метрах.
        self.belt_length = 12.0
        self.belt_width = 2.4
        self.belt_thickness = 0.24
        self.belt_center_z = 0.48
        self.belt_top_z = self.belt_center_z + self.belt_thickness / 2.0
        self.belt_start_x = -self.belt_length / 2.0
        self.belt_end_x = self.belt_length / 2.0
        self.belt_speed = 1.6
        # Коробки идут по центральной оси ленты с постоянным расстоянием
        # между центрами. Значение можно изменить через параметр box_spacing.
        self.box_spacing = box_spacing
        self.box_spawn_x = self.belt_start_x + 0.7

        self.box_ids: list[int] = []
        self.next_spawn_time = 0.25
        # Брак появляется гарантированно, но не с абсолютно постоянным периодом.
        self._boxes_until_defect = self.random.randint(5, 9)
        self._closed = False

        # Кадры обновляются внутри каждого вызова step().
        self.side_frame: np.ndarray | None = None
        self.scan_frame: np.ndarray | None = None
        self.end_frame: np.ndarray | None = None

        p.resetSimulation()
        p.setGravity(0.0, 0.0, -9.81)
        p.setTimeStep(self.time_step)
        p.setPhysicsEngineParameter(
            fixedTimeStep=self.time_step,
            numSolverIterations=50,
            enableConeFriction=1,
        )
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0)

        self._build_scene()
        self._configure_cameras()

        # Начальный вид окна PyBullet. Виртуальные камеры ниже от него не зависят.
        p.resetDebugVisualizerCamera(
            cameraDistance=10.0,
            cameraYaw=45.0,
            cameraPitch=-30.0,
            cameraTargetPosition=[0.0, 0.0, 0.6],
        )

        # Время загрузки GUI и построения сцены не должно превращаться в пачку
        # запоздалых физических шагов при первом вызове step().
        self._last_wall_time = time.perf_counter()

    def _create_static_box(
        self,
        half_extents: list[float],
        position: list[float],
        color: list[float],
    ) -> int:
        """Создать неподвижный прямоугольный элемент сцены."""
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=color,
        )
        return p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=position,
        )

    def _build_scene(self) -> None:
        """Создать пол, ленту, бортики и опоры."""
        # Пол создаётся примитивом, без внешнего URDF. Это также исключает
        # проблемы PyBullet с путями, содержащими кириллицу в Windows.
        self.floor_id = self._create_static_box(
            half_extents=[20.0, 15.0, 0.05],
            position=[0.0, 0.0, -0.05],
            color=[0.72, 0.75, 0.78, 1.0],
        )
        p.changeDynamics(self.floor_id, -1, lateralFriction=0.8)

        self.belt_id = self._create_static_box(
            half_extents=[
                self.belt_length / 2.0,
                self.belt_width / 2.0,
                self.belt_thickness / 2.0,
            ],
            position=[0.0, 0.0, self.belt_center_z],
            color=[0.08, 0.10, 0.12, 1.0],
        )
        p.changeDynamics(self.belt_id, -1, lateralFriction=0.85, restitution=0.02)

        # Бортики немного выше самых низких коробок и идут по всей длине ленты.
        rail_half_width = 0.07
        rail_half_height = 0.30
        rail_z = self.belt_top_z + rail_half_height
        rail_y = self.belt_width / 2.0 + rail_half_width
        self.rail_ids = []
        for y in (-rail_y, rail_y):
            rail_id = self._create_static_box(
                half_extents=[
                    self.belt_length / 2.0,
                    rail_half_width,
                    rail_half_height,
                ],
                position=[0.0, y, rail_z],
                color=[0.86, 0.48, 0.06, 1.0],
            )
            p.changeDynamics(rail_id, -1, lateralFriction=0.55, restitution=0.05)
            self.rail_ids.append(rail_id)

        # Простые опоры делают конструкцию визуально похожей на конвейер.
        for x in (-4.5, -1.5, 1.5, 4.5):
            for y in (-0.9, 0.9):
                self._create_static_box(
                    half_extents=[0.09, 0.09, self.belt_center_z / 2.0],
                    position=[x, y, self.belt_center_z / 2.0],
                    color=[0.30, 0.32, 0.35, 1.0],
                )

    def _configure_cameras(self) -> None:
        """Подготовить неизменяемые матрицы двух виртуальных камер."""
        # Две камеры запрашиваются синхронно на каждом внешнем шаге. Небольшое
        # разрешение по умолчанию позволяет держать около 60 FPS даже на
        # программном рендерере; размер можно передать в конструктор класса.
        aspect = self.frame_width / self.frame_height

        # Общий боковой вид: в кадр попадает весь конвейер.
        self.side_view = p.computeViewMatrix(
            cameraEyePosition=[0.0, -10.5, 5.0],
            cameraTargetPosition=[0.0, 0.0, 0.65],
            cameraUpVector=[0.0, 0.0, 1.0],
        )
        self.side_projection = p.computeProjectionMatrixFOV(
            fov=55.0,
            aspect=aspect,
            nearVal=0.1,
            farVal=40.0,
        )

        # Сканирующая камера смотрит сверху под углом только на часть ленты.
        scan_x = 1.6
        scan_y = 0.0

        self.scan_view = p.computeViewMatrix(
            cameraEyePosition=[scan_x, scan_y, 5.0],
            cameraTargetPosition=[scan_x, scan_y, self.belt_top_z],
            cameraUpVector=[1.0, 0.0, 0.0],
        )

        self.scan_projection = p.computeProjectionMatrixFOV(
            fov=38.0,
            aspect=aspect,
            nearVal=0.1,
            farVal=20.0,
        )

        # Третья камера находится недалеко от конца и смотрит сверху вниз.
        end_camera_x = self.belt_end_x - 1.5
        self.end_view = p.computeViewMatrix(
            cameraEyePosition=[end_camera_x, 0.0, 5.8],
            cameraTargetPosition=[end_camera_x, 0.0, self.belt_top_z],
            # При вертикальном взгляде вектор up должен лежать в плоскости XY.
            cameraUpVector=[1.0, 0.0, 0.0],
        )
        self.end_projection = p.computeProjectionMatrixFOV(
            fov=42.0,
            aspect=aspect,
            nearVal=0.1,
            farVal=15.0,
        )

    def _choose_package_condition(self) -> str:
        """Выдать обычную упаковку или один из периодических видов брака."""
        self._boxes_until_defect -= 1
        if self._boxes_until_defect > 0:
            return "normal"

        self._boxes_until_defect = self.random.randint(5, 9)
        return self.random.choice(DEFECT_CONDITIONS)

    def _create_detailed_box(
        self,
        half_extents: list[float],
        mass: float,
        color: list[float],
        position: list[float],
        orientation: tuple[float, float, float, float],
        condition: str,
    ) -> int:
        """Создать коробку с лентой, этикеткой и визуальными дефектами."""
        hx, hy, hz = half_extents
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)

        # Все детали объединяются в один compound visual shape. В отличие от
        # отдельных fixed links это почти не увеличивает стоимость физики.
        part_half_extents_list: list[list[float]] = []
        positions: list[list[float]] = []
        orientations: list[tuple[float, float, float, float]] = []
        colors: list[list[float]] = []

        def add_part(
            part_half_extents: list[float],
            part_position: list[float],
            part_color: list[float],
            part_orientation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        ) -> None:
            part_half_extents_list.append(part_half_extents)
            positions.append(part_position)
            orientations.append(part_orientation)
            colors.append(part_color)

        cardboard_dark = [
            max(0.0, color[0] * 0.62),
            max(0.0, color[1] * 0.62),
            max(0.0, color[2] * 0.62),
            1.0,
        ]

        if condition == "open":
            # Открытая коробка собрана из дна, четырёх стенок и отогнутых
            # наружу клапанов. Сплошная геометрия для неё не добавляется.
            panel = min(0.018, max(0.010, min(hx, hy, hz) * 0.07))
            add_part(
                [hx - panel, hy - panel, panel / 2.0],
                [0.0, 0.0, -hz + panel / 2.0],
                cardboard_dark,
            )
            add_part([hx, panel / 2.0, hz], [0.0, -hy + panel / 2.0, 0.0], color)
            add_part([hx, panel / 2.0, hz], [0.0, hy - panel / 2.0, 0.0], color)
            add_part([panel / 2.0, hy, hz], [-hx + panel / 2.0, 0.0, 0.0], color)
            add_part([panel / 2.0, hy, hz], [hx - panel / 2.0, 0.0, 0.0], color)

            # Горизонтальные клапаны хорошо видны сканирующей камере.
            flap_y = max(0.06, hy * 0.32)
            flap_x = max(0.06, hx * 0.32)
            add_part([hx * 0.94, flap_y, panel / 2.0], [0.0, -hy - flap_y, hz], color)
            add_part([hx * 0.94, flap_y, panel / 2.0], [0.0, hy + flap_y, hz], color)
            add_part([flap_x, hy * 0.88, panel / 2.0], [-hx - flap_x, 0.0, hz], color)
            add_part([flap_x, hy * 0.88, panel / 2.0], [hx + flap_x, 0.0, hz], color)
        else:
            add_part(half_extents, [0.0, 0.0, 0.0], color)

        tape_color = self.random.choice(
            (
                [0.02, 0.32, 0.96, 1.0],
                [0.92, 0.08, 0.06, 1.0],
                [0.04, 0.82, 0.16, 1.0],
            )
        )
        tape_half_width = min(0.075, hx * 0.28)
        surface_offset = 0.010

        if condition == "torn_tape":
            # Два обрывка ленты оставляют хорошо заметный разрыв по центру.
            tear_half_gap = max(0.025, hy * 0.12)
            segment_half_y = max(0.025, (hy * 0.98 - tear_half_gap) / 2.0)
            segment_y = tear_half_gap + segment_half_y
            for y in (-segment_y, segment_y):
                add_part(
                    [tape_half_width, segment_half_y, surface_offset],
                    [0.0, y, hz + surface_offset],
                    tape_color,
                )
            add_part(
                [tape_half_width * 0.82, surface_offset, hz * 0.72],
                [0.0, -hy - surface_offset, -hz * 0.25],
                tape_color,
            )
            add_part(
                [tape_half_width * 1.10, surface_offset, hz * 0.18],
                [tape_half_width * 0.35, -hy - surface_offset * 1.5, hz * 0.30],
                cardboard_dark,
                p.getQuaternionFromEuler([0.0, 0.0, 0.35]),
            )
        elif condition not in ("open", "missing_tape"):
            # Исправная лента идёт ровно по середине верхней крышки
            # и продолжается по двум боковым граням.
            add_part(
                [tape_half_width, hy * 0.98, surface_offset],
                [0.0, 0.0, hz + surface_offset],
                tape_color,
            )
            for y in (-hy - surface_offset, hy + surface_offset):
                add_part(
                    [tape_half_width, surface_offset, hz * 0.96],
                    [0.0, y, 0.0],
                    tape_color,
                )
        elif condition == "missing_tape":
            # Тёмная щель сверху подчёркивает незаклеенную упаковку.
            add_part(
                [0.009, hy * 0.90, surface_offset],
                [0.0, 0.0, hz + surface_offset],
                [0.12, 0.08, 0.04, 1.0],
            )

        # Светлая складская этикетка находится в верхнем правом углу грани,
        # обращённой к обзорной камере. У дефекта missing_label её нет совсем.
        label_hx = min(0.16, hx * 0.43)
        label_hz = min(0.11, hz * 0.42)
        label_x = max(0.0, hx - label_hx - 0.025)
        label_z = max(0.0, hz - label_hz - 0.025)
        label_y = -hy - 0.014
        label_color = [0.98, 0.98, 0.94, 1.0]
        ink_color = [0.025, 0.030, 0.035, 1.0]
        if condition != "missing_label":
            add_part(
                [label_hx, 0.009, label_hz],
                [label_x, label_y, label_z],
                label_color,
            )

            # Несколько чёрных полос имитируют штрихкод.
            barcode_height = label_hz * 0.58
            for index, width_factor in enumerate((0.75, 1.0, 0.70)):
                stripe_x = label_x - label_hx * 0.52 + index * label_hx * 0.52
                add_part(
                    [0.009 * width_factor, 0.004, barcode_height],
                    [stripe_x, label_y - 0.012, label_z],
                    ink_color,
                )

            if condition != "open":
                # Дублирующая этикетка в переднем правом углу крышки нужна,
                # чтобы бирку было видно сканирующей и конечной камерам сверху.
                available_top_width = max(0.04, hx - tape_half_width)
                top_label_hx = min(0.11, available_top_width * 0.38)
                top_label_hy = min(0.085, hy * 0.30)
                top_label_x = tape_half_width + available_top_width * 0.53
                top_label_y = -hy + top_label_hy + 0.025
                top_label_z = hz + surface_offset * 2.6
                add_part(
                    [top_label_hx * 1.10, top_label_hy * 1.10, surface_offset * 0.35],
                    [top_label_x, top_label_y, top_label_z - surface_offset * 0.35],
                    ink_color,
                )
                add_part(
                    [top_label_hx, top_label_hy, surface_offset * 0.40],
                    [top_label_x, top_label_y, top_label_z],
                    label_color,
                )
                for stripe_index in (-0.5, 0.5):
                    stripe_y = top_label_y + stripe_index * top_label_hy * 0.60
                    add_part(
                        [top_label_hx * 0.68, max(0.004, top_label_hy * 0.055), surface_offset * 0.22],
                        [top_label_x, stripe_y, top_label_z + surface_offset * 0.60],
                        ink_color,
                    )

        if condition == "crushed":
            # Красная метка и косая тёмная полоса делают смятую коробку
            # заметной с обеих камер.
            add_part(
                [min(0.09, hx * 0.25), 0.004, min(0.07, hz * 0.30)],
                [-hx * 0.42, -hy - 0.012, hz * 0.18],
                [0.80, 0.08, 0.05, 1.0],
            )
            add_part(
                [hx * 0.48, hy * 0.10, surface_offset],
                [hx * 0.15, 0.0, hz + surface_offset * 1.5],
                cardboard_dark,
                p.getQuaternionFromEuler([0.0, 0.0, 0.35]),
            )

        if condition == "punctured":
            # Тёмные ромбовидные отверстия и отогнутые края видны как сбоку,
            # так и сверху. Физическая оболочка остаётся устойчивым параллелепипедом.
            hole_size = min(0.075, hx * 0.24, hz * 0.30)
            hole_color = [0.045, 0.035, 0.025, 1.0]
            add_part(
                [hole_size, 0.004, hole_size],
                [-hx * 0.30, -hy - 0.012, -hz * 0.05],
                hole_color,
                p.getQuaternionFromEuler([0.0, 0.0, np.pi / 4.0]),
            )
            top_hole_size = min(0.060, hx * 0.18, hy * 0.18)
            add_part(
                [top_hole_size, top_hole_size, surface_offset],
                [-hx * 0.32, hy * 0.22, hz + surface_offset * 1.5],
                hole_color,
                p.getQuaternionFromEuler([0.0, 0.0, np.pi / 4.0]),
            )
            tear_color = [min(1.0, channel * 1.18) for channel in color[:3]] + [1.0]
            add_part(
                [hole_size * 0.82, 0.003, hole_size * 0.16],
                [-hx * 0.30 + hole_size * 0.82, -hy - 0.016, -hz * 0.05],
                tear_color,
                p.getQuaternionFromEuler([0.0, 0.0, 0.48]),
            )

        if condition == "dented":
            # Тёмная зона удара и расходящиеся складки изображают глубокую вмятину.
            dent_x = -hx * 0.34
            dent_z = hz * 0.05
            dent_size = min(0.065, hx * 0.22, hz * 0.27)
            add_part(
                [dent_size, 0.004, dent_size * 0.72],
                [dent_x, -hy - 0.012, dent_z],
                cardboard_dark,
            )
            for angle in (-0.65, 0.65):
                add_part(
                    [dent_size * 1.45, 0.003, max(0.006, dent_size * 0.08)],
                    [dent_x, -hy - 0.017, dent_z],
                    [0.20, 0.12, 0.055, 1.0],
                    p.getQuaternionFromEuler([0.0, 0.0, angle]),
                )

        # В аппаратном OpenGL некоторых сборок PyBullet цвета отдельных частей
        # createVisualShapeArray теряются, и вся коробка выглядит однотонной.
        # Отдельные fixed links надёжно сохраняют собственный материал и при этом
        # не получают коллизий: физической оболочкой остаётся только base-форма.
        if condition == "open":
            # PyBullet автоматически показывает collision shape белым, если
            # baseVisualShapeIndex=-1. Маленькая прозрачная форма далеко под
            # сценой скрывает оболочку, не закрывая открытые стенки коробки.
            base_visual_shape = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[0.001, 0.001, 0.001],
                rgbaColor=[0.0, 0.0, 0.0, 0.0],
                visualFramePosition=[0.0, 0.0, -100.0],
            )
            link_half_extents = part_half_extents_list
            link_positions = positions
            link_orientations = orientations
            link_colors = colors
        else:
            # У закрытой коробки первая часть — её основной картонный корпус.
            # Используем его как base visual, чтобы он не дублировался белой
            # автоматически созданной оболочкой и не вызывал z-fighting.
            base_visual_shape = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=part_half_extents_list[0],
                rgbaColor=colors[0],
            )
            link_half_extents = part_half_extents_list[1:]
            link_positions = positions[1:]
            link_orientations = orientations[1:]
            link_colors = colors[1:]

        visual_shape_ids = [
            p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=part_half_extents,
                rgbaColor=part_color,
            )
            for part_half_extents, part_color in zip(
                link_half_extents,
                link_colors,
            )
        ]
        part_count = len(visual_shape_ids)
        identity_orientation = [0.0, 0.0, 0.0, 1.0]
        return p.createMultiBody(
            baseMass=mass,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=base_visual_shape,
            basePosition=position,
            baseOrientation=orientation,
            linkMasses=[0.0] * part_count,
            linkCollisionShapeIndices=[-1] * part_count,
            linkVisualShapeIndices=visual_shape_ids,
            linkPositions=link_positions,
            linkOrientations=link_orientations,
            linkInertialFramePositions=[[0.0, 0.0, 0.0]] * part_count,
            linkInertialFrameOrientations=[identity_orientation] * part_count,
            linkParentIndices=[0] * part_count,
            linkJointTypes=[p.JOINT_FIXED] * part_count,
            linkJointAxis=[[0.0, 0.0, 0.0]] * part_count,
        )

    def spawn_box(self) -> int:
        """Создать детализированную коробку по центру в начале ленты."""
        size_x = self.random.uniform(0.35, 0.85)
        size_y = self.random.uniform(0.30, 0.75)
        size_z = self.random.uniform(0.25, 0.70)
        condition = self._choose_package_condition()
        if condition == "crushed":
            size_z *= self.random.uniform(0.48, 0.68)

        half_extents = [size_x / 2.0, size_y / 2.0, size_z / 2.0]

        # Оттенки складского картона остаются немного разными у каждой коробки.
        color = self.random.choice(
            (
                [0.62, 0.39, 0.18, 1.0],
                [0.72, 0.50, 0.26, 1.0],
                [0.54, 0.32, 0.15, 1.0],
                [0.67, 0.46, 0.25, 1.0],
            )
        ).copy()
        shade = self.random.uniform(0.88, 1.08)
        color[:3] = [min(1.0, channel * shade) for channel in color[:3]]
        mass = self.random.uniform(0.4, 4.5)

        spawn_x = self.box_spawn_x
        spawn_y = 0.0
        spawn_z = self.belt_top_z + size_z / 2.0 + 0.01
        orientation = p.getQuaternionFromEuler([0.0, 0.0, 0.0])

        box_id = self._create_detailed_box(
            half_extents=half_extents,
            mass=mass,
            color=color,
            position=[spawn_x, spawn_y, spawn_z],
            orientation=orientation,
            condition=condition,
        )
        p.changeDynamics(
            box_id,
            -1,
            lateralFriction=0.72,
            spinningFriction=0.02,
            rollingFriction=0.01,
            restitution=0.08,
            linearDamping=0.04,
            angularDamping=0.08,
        )
        # Коробка сразу получает скорость ленты: так заданный интервал
        # превращается в постоянное расстояние, без сближения при разгоне.
        p.resetBaseVelocity(
            box_id,
            linearVelocity=[self.belt_speed, 0.0, 0.0],
            angularVelocity=[0.0, 0.0, 0.0],
        )
        self.box_ids.append(box_id)
        return box_id

    def _has_spawn_clearance(self) -> bool:
        """Проверить, отъехала ли последняя коробка на заданное расстояние."""
        if not self.box_ids:
            return True

        last_position, _ = p.getBasePositionAndOrientation(self.box_ids[-1])
        return last_position[0] >= self.box_spawn_x + self.box_spacing

    def _is_on_or_just_above_belt(self, box_id: int) -> bool:
        """Проверить контакт с лентой или малый зазор прямо над ней."""
        position, _ = p.getBasePositionAndOrientation(box_id)
        if not (
            self.belt_start_x <= position[0] <= self.belt_end_x
            and -self.belt_width / 2.0 <= position[1] <= self.belt_width / 2.0
        ):
            return False

        if p.getContactPoints(bodyA=box_id, bodyB=self.belt_id):
            return True

        aabb_min, aabb_max = p.getAABB(box_id)
        return (
            aabb_min[2] <= self.belt_top_z + 0.08
            and aabb_max[2] >= self.belt_top_z - 0.02
        )

    def _drive_boxes(self) -> None:
        """Передавать коробкам движение ленты ограниченной горизонтальной силой."""
        for box_id in self.box_ids:
            if not self._is_on_or_just_above_belt(box_id):
                continue

            position, _ = p.getBasePositionAndOrientation(box_id)
            velocity, _ = p.getBaseVelocity(box_id)
            speed_error = self.belt_speed - velocity[0]

            # Сила действует только вперёд. Ограничение ускорения предотвращает
            # рывки у тяжёлых и лёгких коробок и не фиксирует их скорость жёстко.
            if speed_error > 0.0:
                mass = p.getDynamicsInfo(box_id, -1)[0]
                acceleration = min(14.0, 8.0 * speed_error)
                p.applyExternalForce(
                    objectUniqueId=box_id,
                    linkIndex=-1,
                    forceObj=[mass * acceleration, 0.0, 0.0],
                    posObj=position,
                    flags=p.WORLD_FRAME,
                )

    def _remove_departed_boxes(self) -> None:
        """Удалить коробки после конца ленты или при касании пола."""
        remaining: list[int] = []
        for box_id in self.box_ids:
            position, _ = p.getBasePositionAndOrientation(box_id)
            departed = position[0] > self.belt_end_x + 1.0
            touches_floor = bool(
                p.getContactPoints(bodyA=box_id, bodyB=self.floor_id)
            )
            out_of_scene = position[2] < -1.0 or abs(position[1]) > 6.0
            if departed or touches_floor or out_of_scene:
                p.removeBody(box_id)
            else:
                remaining.append(box_id)
        self.box_ids = remaining

    def _render_rgb(self, view: list[float], projection: list[float]) -> np.ndarray:
        """Получить через PyBullet обычный RGB-массив NumPy."""
        _, _, rgba, _, _ = p.getCameraImage(
            width=self.frame_width,
            height=self.frame_height,
            viewMatrix=view,
            projectionMatrix=projection,
            # Tiny Renderer не блокирует GUI-поток и одинаково отображает
            # материалы составных коробок на разных видеодрайверах.
            renderer=p.ER_TINY_RENDERER,
            flags=p.ER_NO_SEGMENTATION_MASK,
        )
        rgba_array = np.asarray(rgba, dtype=np.uint8).reshape(
            self.frame_height,
            self.frame_width,
            4,
        )

        # Альфа-канал для кадров камер не нужен.
        return rgba_array[:, :, :3].copy()

    def get_side_frame(self) -> np.ndarray:
        """Вернуть RGB-кадр общей боковой камеры."""
        return self._render_rgb(self.side_view, self.side_projection)

    def get_scan_frame(self) -> np.ndarray:
        """Вернуть RGB NumPy-массив сканирующей камеры."""
        return self._render_rgb(self.scan_view, self.scan_projection)

    def get_end_frame(self) -> np.ndarray:
        """Вернуть RGB-кадр верхней камеры возле конца конвейера."""
        return self._render_rgb(self.end_view, self.end_projection)

    def step(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Продвинуть физику и получить свежие кадры трёх камер."""
        if self._closed:
            raise RuntimeError("Симуляция уже закрыта.")

        now = time.perf_counter()
        # До 0,5 с компенсируем полностью: две камеры могут отрисовываться
        # медленно даже на мощной видеокарте из-за синхронного чтения кадров.
        elapsed = min(now - self._last_wall_time, 0.50)
        self._last_wall_time = now
        self._physics_accumulator += max(0.0, elapsed)

        # Отрисовка двух камер обычно медленнее одного шага физики 1/240 с.
        # Поэтому между кадрами выполняется несколько фиксированных подшагов.
        # Координаты объектов при этом никогда не задаются вручную.
        substeps = 0
        max_substeps = 60
        while self._physics_accumulator >= self.time_step and substeps < max_substeps:
            if (
                self.simulation_time >= self.next_spawn_time
                and self._has_spawn_clearance()
            ):
                self.spawn_box()

            self._drive_boxes()
            p.stepSimulation()
            self.simulation_time += self.time_step
            self._physics_accumulator -= self.time_step
            substeps += 1

        # Не переносим большой долг по времени после паузы или перетаскивания
        # окна: это защищает сцену от длинного рывка при возвращении к ней.
        if substeps == max_substeps:
            self._physics_accumulator = min(
                self._physics_accumulator,
                self.time_step,
            )

        self._remove_departed_boxes()

        # Все три камеры запрашиваются на каждом внешнем шаге симуляции.
        self.side_frame = self.get_side_frame()
        self.scan_frame = self.get_scan_frame()
        self.end_frame = self.get_end_frame()
        return self.side_frame, self.scan_frame, self.end_frame

    def close(self) -> None:
        """Закрыть соединение с PyBullet."""
        if self._closed:
            return
        if p.isConnected(self.client_id):
            p.disconnect(self.client_id)
        self._closed = True


def main() -> None:
    simulation = ConveyorSimulation()
    preview = CameraPreview(scale=2)

    try:
        while p.isConnected(simulation.client_id) and not preview.closed:
            side_frame, scan_frame, end_frame = simulation.step()

            processed_scan_frame = process_scan_frame(scan_frame)

            preview.update((
                side_frame,
                processed_scan_frame,
                end_frame,
            ))

            # Клавиша Q обрабатывается непосредственно в окне PyBullet.
            keyboard_events = p.getKeyboardEvents()
            q_pressed = any(
                keyboard_events.get(key, 0) & p.KEY_WAS_TRIGGERED
                for key in (ord("q"), ord("Q"))
            )
            if q_pressed:
                break
    finally:
        preview.close()
        simulation.close()


if __name__ == "__main__":
    main()
