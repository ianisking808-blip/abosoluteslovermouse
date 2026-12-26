"""
BETTA SOLVER — hand-tracking air mouse
A desktop air mouse controlled by a three-finger target and pinky click.
"""

import sys
import time
import math

import cv2
import mediapipe as mp
import numpy as np
import pyautogui

from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QImage, QPixmap, QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QSlider,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFrame, QSizePolicy
)

APP_NAME = "BETTA SOLVER"
CAM_W, CAM_H = 960, 600


class OneEuroFilter:
    """Adaptive low-pass filter: stable when still, responsive when moving."""
    def __init__(self, min_cutoff=1.25, beta=0.035, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def filter(self, value, timestamp):
        if self.t_prev is None:
            self.t_prev, self.x_prev = timestamp, value
            return value
        dt = max(timestamp - self.t_prev, 1e-4)
        dx = (value - self.x_prev) / dt
        a_d = self.alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self.alpha(cutoff, dt)
        x_hat = a * value + (1.0 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, timestamp
        return x_hat

    def reset(self):
        self.x_prev = self.t_prev = None
        self.dx_prev = 0.0


class CameraWorker(QThread):
    frame_ready = Signal(QImage)
    target_ready = Signal(float, float)
    click_ready = Signal()
    status_ready = Signal(str)
    fps_ready = Signal(float)

    def __init__(self):
        super().__init__()
        self.running = True
        self.tracking_enabled = True
        self.filter_x = OneEuroFilter()
        self.filter_y = OneEuroFilter()
        self.last_click = 0.0
        self.pinky_was_up = False
        self.pinky_candidate_frames = 0
        self.last_fps_time = time.perf_counter()
        self.frames = 0
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.70,
        )

    def set_tracking(self, enabled):
        self.tracking_enabled = enabled

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        cap.set(cv2.CAP_PROP_FPS, 60)
        if not cap.isOpened():
            self.status_ready.emit("CAMERA NOT FOUND — check camera permissions")
            self.hands.close()
            return

        while self.running:
            ok, frame = cap.read()
            if not ok:
                self.msleep(8)
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self.hands.process(rgb)

            if self.tracking_enabled and result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                h, w = frame.shape[:2]
                pts = hand.landmark

                # Thumb, index and middle fingertips form the cursor triangle.
                ids = (4, 8, 12)
                coords = [(int(pts[i].x * w), int(pts[i].y * h)) for i in ids]
                cx = sum(p[0] for p in coords) / 3.0
                cy = sum(p[1] for p in coords) / 3.0

                # Keep a small edge margin so the cursor can reach screen edges.
                nx = np.clip((cx / w - 0.04) / 0.92, 0.0, 1.0)
                ny = np.clip((cy / h - 0.04) / 0.92, 0.0, 1.0)
                now = time.perf_counter()
                sx = self.filter_x.filter(float(nx), now)
                sy = self.filter_y.filter(float(ny), now)
                self.target_ready.emit(sx, sy)

                # Pinky-spread click: measure how far the pinky tip has
                # moved away from the ring-finger tip, relative to palm width.
                # This works when the hand is rotated; it does not depend on
                # the pinky pointing toward the top of the camera image.
                def dist2d(a, b):
                    return math.hypot(a.x - b.x, a.y - b.y)

                palm_width = max(dist2d(pts[5], pts[17]), 1e-5)
                pinky_spread = dist2d(pts[20], pts[16]) / palm_width

                # Also require the pinky to be reasonably straight so a
                # naturally wide/curled hand is less likely to click.
                v1 = np.array([pts[17].x - pts[18].x,
                               pts[17].y - pts[18].y])
                v2 = np.array([pts[20].x - pts[18].x,
                               pts[20].y - pts[18].y])
                denom = max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-8)
                pinky_angle = math.degrees(math.acos(
                    float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
                ))

                # Hysteresis: a higher threshold to press, lower to release.
                # Require 3 consecutive frames to reject landmark jitter.
                if self.pinky_was_up:
                    pinky_gesture = pinky_spread > 0.68 and pinky_angle > 130
                else:
                    pinky_gesture = pinky_spread > 0.86 and pinky_angle > 145

                if pinky_gesture:
                    self.pinky_candidate_frames += 1
                else:
                    self.pinky_candidate_frames = 0

                pinky_confirmed = self.pinky_candidate_frames >= 3
                if (pinky_confirmed and not self.pinky_was_up
                        and now - self.last_click > 0.35):
                    self.click_ready.emit()
                    self.last_click = now
                    self.pinky_was_up = True
                elif not pinky_gesture and self.pinky_candidate_frames == 0:
                    self.pinky_was_up = False

                # Draw a clean hand skeleton and target triangle.
                for a, b in mp.solutions.hands.HAND_CONNECTIONS:
                    p1 = (int(pts[a].x * w), int(pts[a].y * h))
                    p2 = (int(pts[b].x * w), int(pts[b].y * h))
                    cv2.line(frame, p1, p2, (220, 220, 220), 2, cv2.LINE_AA)
                for p in pts:
                    cv2.circle(frame, (int(p.x * w), int(p.y * h)), 3,
                               (255, 255, 255), -1, cv2.LINE_AA)

                tri = np.array(coords, dtype=np.int32)
                cv2.polylines(frame, [tri], True, (255, 255, 255), 2, cv2.LINE_AA)
                center = (int(cx), int(cy))
                cv2.circle(frame, center, 17, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.circle(frame, center, 4, (255, 255, 255), -1, cv2.LINE_AA)
                self.status_ready.emit("TARGET LOCKED")
            else:
                self.pinky_was_up = False
                self.pinky_candidate_frames = 0
                if self.tracking_enabled:
                    self.status_ready.emit("SEARCHING FOR HAND")
                else:
                    self.status_ready.emit("TRACKING PAUSED")

            h, w = frame.shape[:2]
            cv2.putText(frame, "BETTA // SOLVER", (22, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 2, cv2.LINE_AA)
            cv2.putText(frame, "LIVE HAND FEED", (22, h - 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1, cv2.LINE_AA)

            rgb_out = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hh, ww, ch = rgb_out.shape
            qimg = QImage(rgb_out.data, ww, hh, ch * ww, QImage.Format_RGB888).copy()
            self.frame_ready.emit(qimg)

            self.frames += 1
            elapsed = time.perf_counter() - self.last_fps_time
            if elapsed >= 1.0:
                self.fps_ready.emit(self.frames / elapsed)
                self.frames = 0
                self.last_fps_time = time.perf_counter()

        cap.release()
        self.hands.close()

    def stop(self):
        self.running = False
        self.wait(1500)


class StatCard(QFrame):
    def __init__(self, label, value):
        super().__init__()
        self.setObjectName("statCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        self.value = QLabel(value)
        self.value.setObjectName("statValue")
        self.caption = QLabel(label.upper())
        self.caption.setObjectName("statCaption")
        layout.addWidget(self.value)
        layout.addWidget(self.caption)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1180, 790)
        self.mouse_enabled = False
        self.tracking_enabled = True
        self.sensitivity = 1.0
        self.last_move = 0.0
        self.target = None
        self.screen_w, self.screen_h = pyautogui.size()
        self.click_count = 0

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setContentsMargins(28, 24, 28, 24)
        main.setSpacing(18)

        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title = QLabel("BETTA <span style='color:#a6a6a6'>SOLVER</span>")
        title.setObjectName("mainTitle")
        subtitle = QLabel("HAND-TRACKING INTERFACE  /  AIR MOUSE SYSTEM")
        subtitle.setObjectName("subtitle")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header.addLayout(title_col)
        header.addStretch()
        self.system_badge = QLabel("● SYSTEM STANDBY")
        self.system_badge.setObjectName("systemBadge")
        header.addWidget(self.system_badge, alignment=Qt.AlignVCenter)
        main.addLayout(header)

        self.preview = QLabel("INITIALISING CAMERA FEED...")
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(440)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main.addWidget(self.preview, 1)

        stats = QGridLayout()
        stats.setSpacing(12)
        self.stat_status = StatCard("Tracking status", "SEARCHING")
        self.stat_fps = StatCard("Camera FPS", "--")
        self.stat_clicks = StatCard("Clicks", "0")
        stats.addWidget(self.stat_status, 0, 0)
        stats.addWidget(self.stat_fps, 0, 1)
        stats.addWidget(self.stat_clicks, 0, 2)
        main.addLayout(stats)

        controls = QHBoxLayout()
        self.track_btn = QPushButton("PAUSE TRACKING")
        self.track_btn.clicked.connect(self.toggle_tracking)
        self.mouse_btn = QPushButton("ENABLE MOUSE")
        self.mouse_btn.setObjectName("primaryButton")
        self.mouse_btn.clicked.connect(self.toggle_mouse)
        controls.addWidget(self.track_btn)
        controls.addWidget(self.mouse_btn)
        controls.addSpacing(12)
        controls.addWidget(QLabel("SENSITIVITY"))
        self.sensitivity_slider = QSlider(Qt.Horizontal)
        self.sensitivity_slider.setRange(50, 150)
        self.sensitivity_slider.setValue(100)
        self.sensitivity_slider.setFixedWidth(150)
        self.sensitivity_slider.valueChanged.connect(self.change_sensitivity)
        controls.addWidget(self.sensitivity_slider)
        controls.addStretch()
        main.addLayout(controls)

        footer = QLabel("THUMB + INDEX + MIDDLE = CURSOR TARGET     /     SPREAD PINKY OUTWARD = LEFT CLICK")
        footer.setObjectName("footer")
        footer.setAlignment(Qt.AlignCenter)
        main.addWidget(footer)

        self.setStyleSheet("""
            QWidget#root { background:#090909; color:#eeeeee; }
            QLabel#mainTitle { font-size:30px; font-weight:800; letter-spacing:2px; }
            QLabel#subtitle, QLabel#footer { color:#888888; font-size:10px; letter-spacing:1.5px; }
            QLabel#systemBadge { color:#d9d9d9; border:1px solid #444; padding:9px 13px; font-size:10px; letter-spacing:1px; }
            QLabel#preview { background:#050505; border:1px solid #343434; color:#777; }
            QFrame#statCard { background:#111111; border:1px solid #292929; }
            QLabel#statValue { color:#f2f2f2; font-size:20px; font-weight:700; }
            QLabel#statCaption { color:#777777; font-size:9px; letter-spacing:1.3px; }
            QPushButton { background:#171717; color:#eeeeee; border:1px solid #454545; padding:12px 18px; font-size:10px; font-weight:700; letter-spacing:1px; }
            QPushButton:hover { background:#292929; border-color:#aaaaaa; }
            QPushButton#primaryButton { background:#eeeeee; color:#080808; border:1px solid #eeeeee; }
            QPushButton#primaryButton:hover { background:#cfcfcf; }
            QSlider::groove:horizontal { height:3px; background:#383838; }
            QSlider::handle:horizontal { background:#eeeeee; width:12px; margin:-5px 0; }
        """)

        self.worker = CameraWorker()
        self.worker.frame_ready.connect(self.update_frame)
        self.worker.target_ready.connect(self.update_target)
        self.worker.click_ready.connect(self.do_click)
        self.worker.status_ready.connect(self.update_status)
        self.worker.fps_ready.connect(lambda f: self.stat_fps.value.setText(f"{f:.0f}"))
        self.worker.start()

        self.move_timer = QTimer(self)
        self.move_timer.timeout.connect(self.move_mouse)
        self.move_timer.start(8)

    def update_frame(self, image):
        pix = QPixmap.fromImage(image)
        self.preview.setPixmap(pix.scaled(
            self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))

    def update_target(self, x, y):
        self.target = (x, y)

    def move_mouse(self):
        if not self.mouse_enabled or not self.tracking_enabled or self.target is None:
            return
        now = time.perf_counter()
        if now - self.last_move < 1 / 90:
            return
        x, y = self.target
        x = 0.5 + (x - 0.5) * self.sensitivity
        y = 0.5 + (y - 0.5) * self.sensitivity
        px = int(np.clip(x, 0, 1) * (self.screen_w - 1))
        py = int(np.clip(y, 0, 1) * (self.screen_h - 1))
        try:
            pyautogui.moveTo(px, py, _pause=False)
        except pyautogui.FailSafeException:
            self.mouse_enabled = False
            self.mouse_btn.setText("ENABLE MOUSE")
            self.system_badge.setText("● FAILSAFE STOP")
        self.last_move = now

    def do_click(self):
        if self.mouse_enabled and self.tracking_enabled:
            try:
                pyautogui.click(_pause=False)
                self.click_count += 1
                self.stat_clicks.value.setText(str(self.click_count))
            except pyautogui.FailSafeException:
                self.toggle_mouse()

    def update_status(self, status):
        self.stat_status.value.setText(status)
        if status == "TARGET LOCKED":
            self.system_badge.setText("● TRACKING ACTIVE")
        elif status == "TRACKING PAUSED":
            self.system_badge.setText("● TRACKING PAUSED")
        elif status.startswith("CAMERA"):
            self.system_badge.setText("● CAMERA ERROR")
        else:
            self.system_badge.setText("● SEARCHING")

    def toggle_tracking(self):
        self.tracking_enabled = not self.tracking_enabled
        self.worker.set_tracking(self.tracking_enabled)
        self.track_btn.setText("PAUSE TRACKING" if self.tracking_enabled else "RESUME TRACKING")
        if not self.tracking_enabled:
            self.mouse_enabled = False
            self.mouse_btn.setText("ENABLE MOUSE")

    def toggle_mouse(self):
        self.mouse_enabled = not self.mouse_enabled
        self.mouse_btn.setText("DISABLE MOUSE" if self.mouse_enabled else "ENABLE MOUSE")

    def change_sensitivity(self, value):
        self.sensitivity = value / 100.0

    def closeEvent(self, event):
        self.move_timer.stop()
        self.worker.stop()
        event.accept()


def main():
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0
    app = QApplication(sys.argv)
    app.setFont(QFont("Arial", 10))
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
