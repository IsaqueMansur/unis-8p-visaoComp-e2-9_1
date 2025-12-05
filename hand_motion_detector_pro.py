#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time
from collections import deque
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import unicodedata


# -------------------- Utils de texto e UI --------------------

def ascii_safe(s: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFKD', s)
                   if not unicodedata.combining(c))


def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thickness=1, bg=(0, 0, 0)):
    text = ascii_safe(text)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, bg, thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_status_bar(img, direction: str, info: str, color=(90,90,90)) -> None:
    h, w = img.shape[:2]
    bar_h = 28
    cv2.rectangle(img, (0, 0), (w, bar_h), color, -1)
    put_text(img, direction, (10, 20), scale=0.7)
    put_text(img, info, (w-10-8*len(ascii_safe(info)), 20), scale=0.7)


def draw_center_banner(img, direction: str):
    """Banner central GRANDE: APROXIMANDO / DISTANCIANDO / ESTAVEL."""
    h, w = img.shape[:2]
    if direction == "APROXIMANDO":
        msg = "APROXIMANDO"
        color = (40, 200, 40)   # verde
    elif direction == "DISTANCIANDO":
        msg = "DISTANCIANDO"
        color = (40, 40, 220)   # vermelho (BGR)
    elif direction in ("ESTAVEL", "ESTAVEL"):
        msg = "ESTAVEL"
        color = (90, 90, 90)    # cinza
    else:
        msg = "SEM MOVIMENTO"
        color = (90, 90, 90)

    # Caixa translúcida central
    overlay = img.copy()
    box_w, box_h = int(w*0.6), 90
    x0 = (w - box_w)//2
    y0 = (h - box_h)//2
    cv2.rectangle(overlay, (x0, y0), (x0+box_w, y0+box_h), color, -1)
    cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)

    # Texto grande com sombra
    text_scale = 1.5
    text_th = 3
    (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, text_scale, text_th)
    tx = x0 + (box_w - tw)//2
    ty = y0 + (box_h + th)//2 - 6
    cv2.putText(img, msg, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0,0,0), text_th+2, cv2.LINE_AA)
    cv2.putText(img, msg, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, text_scale, (255,255,255), text_th, cv2.LINE_AA)


def spotlight(img: np.ndarray, roi_rect: Tuple[int, int, int, int],
              blur_ksize: int = 25, darken: float = 0.45) -> np.ndarray:
    x, y, w, h = roi_rect
    H, W = img.shape[:2]
    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    blurred = cv2.GaussianBlur(img, (k, k), 0)
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
    bg = (blurred * (1.0 - darken)).astype(np.uint8)
    mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    out = np.where(mask3 == 255, img, bg)
    return out


def draw_screen_border(img, color, thickness=8):
    H, W = img.shape[:2]
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), color, thickness)


def draw_intensity_bar(img, pct: float, color=(255, 255, 255)):
    H, W = img.shape[:2]
    bar_w, bar_h = int(W * 0.35), 10
    x0 = int((W - bar_w) / 2)
    y0 = H - 18
    cv2.rectangle(img, (x0, y0), (x0 + bar_w, y0 + bar_h), (70, 70, 70), -1)
    fill = int(bar_w * max(0.0, min(1.0, abs(pct) / 100.0)))
    cv2.rectangle(img, (x0, y0), (x0 + fill, y0 + bar_h), color, -1)
    put_text(img, f"INTENSIDADE: {abs(pct):.0f}%", (x0, y0 - 6), scale=0.5)


def draw_arrow_to_roi(img, roi_rect, color=(0, 255, 0), thickness=4):
    H, W = img.shape[:2]
    cx, cy = W // 2, H // 2
    x, y, rw, rh = roi_rect
    rx, ry = x + rw // 2, y + rh // 2
    cv2.arrowedLine(img, (cx, cy), (rx, ry), color, thickness, tipLength=0.18)


def color_for_direction(direction: str):
    if direction == "APROXIMANDO":
        return (40, 200, 40)
    if direction == "DISTANCIANDO":
        return (40, 40, 220)
    return (90, 90, 90)


def draw_centroid_trail(img, points: deque):
    for i in range(1, len(points)):
        if points[i - 1] is None or points[i] is None:
            continue
        col = (255, 255, 255)
        cv2.line(img, points[i - 1], points[i], col, 2, cv2.LINE_AA)
        cv2.circle(img, points[i], 4, col, -1, cv2.LINE_AA)


# -------------------- Máscara de pele + movimento --------------------

def skin_mask_ycrcb_hsv(bgr: np.ndarray) -> np.ndarray:
    # YCrCb
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    mask_ycrcb = cv2.inRange(ycrcb, (0, 133, 77), (255, 180, 135))

    # HSV (duas faixas de tom de pele)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lower1 = (0, 30, 60);  upper1 = (25, 255, 255)
    lower2 = (160, 30, 60); upper2 = (180, 255, 255)
    mask_hsv = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)

    mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)

    # limpeza forte
    mask = cv2.medianBlur(mask, 5)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    return mask


# -------------------- Detector principal --------------------

class HandMotionDetectorPro:
    def __init__(
        self,
        source: Union[str, int] = 0,
        min_area: int = 3000,
        approach_threshold_pct: float = 10.0,
        flow_threshold_px: float = 0.35,
        ema_alpha: float = 0.25,
        display_scale: float = 1.0,
        var_threshold: float = 24.0,
        history: int = 600,
        no_shadows: bool = True,
    ) -> None:
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Não foi possível abrir a fonte de vídeo: {source}")

        # Respeitar FPS de arquivo
        self.source_is_cam = isinstance(source, int) or (isinstance(source, str) and source.isdigit())
        self.play_delay = 1
        if not self.source_is_cam:
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.play_delay = max(1, int(1000 / fps))

        # Subtrator de fundo
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=not no_shadows
        )
        self._warmup_frames = 60
        self.learning_rate_after_warmup = 0.0

        # Parâmetros
        self.min_area = min_area
        self.approach_threshold_pct = approach_threshold_pct
        self.flow_threshold_px = flow_threshold_px
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 0.9))
        self.display_scale = display_scale

        # Estado
        self.prev_area_ema: Optional[float] = None
        self.prev_gray: Optional[np.ndarray] = None
        self._last_dir = "ESTAVEL"
        self._stable_dir = "ESTAVEL"
        self._state_count = 0
        self._state_min_frames = 4

        self._last_announced_dir = "ESTAVEL" 

        self.fps = None
        self.fps_smoothing = 0.9
        self.paused = False
        self.centroid_trail = deque(maxlen=3)

        # Edges
        self.canny1, self.canny2 = 60, 120
        self.sobel_ksize = 3

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(frame, (5, 5), 0)

    def _foreground_mask(self, frame: np.ndarray, lr: float) -> np.ndarray:
        fg = self.bg.apply(frame, learningRate=lr)
        _, bin_fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        bin_fg = cv2.morphologyEx(bin_fg, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
        bin_fg = cv2.morphologyEx(bin_fg, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)), iterations=1)
        bin_fg = cv2.dilate(bin_fg, None, iterations=2)
        return bin_fg

    @staticmethod
    def _contour_is_hand_like(cnt: np.ndarray, min_area: int) -> bool:
        area = cv2.contourArea(cnt)
        if area < min_area:
            return False
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(h + 1e-6)
        if not (0.4 <= aspect <= 3.0):
            return False
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull) + 1e-6
        solidity = area / hull_area
        extent = area / float(w * h + 1e-6)
        if solidity < 0.5 or not (0.15 <= extent <= 0.95):
            return False
        return True

    def _largest_hand_contour(self, mask: np.ndarray) -> Optional[np.ndarray]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        hand_like = [c for c in contours if self._contour_is_hand_like(c, self.min_area)]
        if not hand_like:
            return None
        return max(hand_like, key=cv2.contourArea)

    def _radial_flow(self, flow: np.ndarray, roi: Tuple[int, int, int, int]) -> float:
        x, y, w, h = roi
        if w < 8 or h < 8:
            return 0.0
        step = max(4, min(w, h) // 20)
        cx, cy = x + w // 2, y + h // 2
        vals = []
        for yy in range(y + step // 2, y + h, step):
            for xx in range(x + step // 2, x + w, step):
                fx, fy = flow[yy, xx]
                rx, ry = (xx - cx), (yy - cy)
                rn = (rx * rx + ry * ry) ** 0.5 + 1e-6
                radial = (fx * rx + fy * ry) / rn
                vals.append(radial)
        if not vals:
            return 0.0
        return float(np.median(vals))

    def _infer_direction_fused(self, area: float, flow_radial: float) -> Tuple[str, float, float]:
        if area <= 0:
            return "SEM MOVIMENTO", 0.0, flow_radial
        if self.prev_area_ema is None:
            self.prev_area_ema = area
            return "ESTAVEL", 0.0, flow_radial

        area_ema = self.ema_alpha * area + (1 - self.ema_alpha) * self.prev_area_ema
        delta_pct = 100.0 * (area_ema - self.prev_area_ema) / max(self.prev_area_ema, 1e-6)
        self.prev_area_ema = area_ema

        enterA = self.approach_threshold_pct
        exitA  = max(3.0, self.approach_threshold_pct * 0.7)
        enterF = self.flow_threshold_px
        exitF  = max(0.15, self.flow_threshold_px * 0.6)

        vote_approach = (delta_pct > enterA) and (flow_radial > enterF)
        vote_recede   = (delta_pct < -enterA) and (flow_radial < -enterF)

        if vote_approach:
            raw_dir = "APROXIMANDO"
        elif vote_recede:
            raw_dir = "DISTANCIANDO"
        else:
            if delta_pct > (enterA * 1.8) or flow_radial > (enterF * 2.5):
                raw_dir = "APROXIMANDO"
            elif delta_pct < (-enterA * 1.8) or flow_radial < (-enterF * 2.5):
                raw_dir = "DISTANCIANDO"
            else:
                raw_dir = "ESTAVEL"

        if not hasattr(self, "_last_dir_raw"):
            self._last_dir_raw = "ESTAVEL"
        self._last_dir_raw = raw_dir

        if self._stable_dir != raw_dir:
            self._state_count += 1
            if self._state_count >= self._state_min_frames:
                self._stable_dir = raw_dir
                self._state_count = 0
        else:
            self._state_count = 0

        return self._stable_dir, float(delta_pct), float(flow_radial)

    def _edges_on_roi(self, gray: np.ndarray, roi_rect: Tuple[int, int, int, int]):
        x, y, w, h = roi_rect
        roi = gray[y:y + h, x:x + w]
        canny = cv2.Canny(roi, self.canny1, self.canny2)
        gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=self.sobel_ksize)
        gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=self.sobel_ksize)
        mag = cv2.magnitude(gx, gy)
        mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return canny, mag_norm

    def _update_fps(self, t_start: float) -> float:
        dt = max(time.time() - t_start, 1e-6)
        inst = 1.0 / dt
        if self.fps is None:
            self.fps = inst
        else:
            self.fps = self.fps_smoothing * self.fps + (1 - self.fps_smoothing) * inst
        return self.fps

    def loop(self):
        while True:
            t0 = time.time()

            if not self.paused:
                ok, frame = self.cap.read()
                if not ok:
                    print("Fim do stream ou erro de leitura.")
                    break

                if self.display_scale != 1.0:
                    frame = cv2.resize(frame, None, fx=self.display_scale, fy=self.display_scale,
                                       interpolation=cv2.INTER_AREA)

                frame_blur = self._preprocess(frame)
                gray = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2GRAY)

                if self._warmup_frames > 0:
                    lr = -1.0
                    self._warmup_frames -= 1
                else:
                    lr = self.learning_rate_after_warmup

                mask_skin = skin_mask_ycrcb_hsv(frame_blur)
                mask_fg = self._foreground_mask(frame_blur, lr)
                combined = cv2.bitwise_and(mask_fg, mask_skin)

                cnt = self._largest_hand_contour(combined)
                overlay = frame.copy()
                direction = "ESTAVEL"; delta_pct = 0.0; flow_rad = 0.0

                # Fluxo óptico entre frames
                flow = None
                if self.prev_gray is not None:
                    flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray,
                                                        None, 0.5, 3, 15, 3, 5, 1.2, 0)
                self.prev_gray = gray.copy()

                if cnt is not None:
                    area = float(cv2.contourArea(cnt))
                    x, y, w, h = cv2.boundingRect(cnt)

                    # padding fixo para reduzir "respiração" da ROI
                    pad = 20
                    x = max(0, x - pad)
                    y = max(0, y - pad)
                    w = min(frame.shape[1] - x, w + 2 * pad)
                    h = min(frame.shape[0] - y, h + 2 * pad)

                    if flow is not None:
                        flow_rad = self._radial_flow(flow, (x, y, w, h))
                    else:
                        flow_rad = 0.0

                    direction, delta_pct, flow_rad = self._infer_direction_fused(area, flow_rad)

                    # Foco visual + ROI + edges
                    overlay = spotlight(frame, (x, y, w, h), blur_ksize=25, darken=0.45)
                    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 220, 0), 2)
                    put_text(overlay, f"Area: {int(area)} px", (10, 24))

                    canny, sobel = self._edges_on_roi(gray, (x, y, w, h))
                    cv2.imshow("ROI - Canny", cv2.cvtColor(canny, cv2.COLOR_GRAY2BGR))
                    cv2.imshow("ROI - Sobel", cv2.cvtColor(sobel, cv2.COLOR_GRAY2BGR))

                    # UI: borda, seta, trilha, intensidade
                    state_color = color_for_direction(direction)
                    draw_screen_border(overlay, state_color, thickness=8)
                    thickness = max(3, int(3 + 0.04 * (abs(delta_pct) + 15 * abs(flow_rad))))
                    draw_arrow_to_roi(overlay, (x, y, w, h), color=state_color, thickness=thickness)
                    cx, cy = x + w // 2, y + h // 2
                    self.centroid_trail.append((cx, cy))
                    draw_centroid_trail(overlay, self.centroid_trail)

                    intensity = np.clip(abs(delta_pct) + 25 * abs(flow_rad), 0, 100)
                    draw_intensity_bar(overlay, float(intensity), color=state_color)

                else:
                    self.centroid_trail.append(None)
                    cv2.imshow("ROI - Canny", np.zeros((120, 160, 3), dtype=np.uint8))
                    cv2.imshow("ROI - Sobel", np.zeros((120, 160, 3), dtype=np.uint8))

                # ---- Banner central explícito ----
                draw_center_banner(overlay, direction)

                # Log no console quando a direção mudar (e beep opcional no Windows)
                if direction != self._last_announced_dir:
                    print(f"[DIRECAO] {direction} | Δarea={delta_pct:+.1f}% | flow={flow_rad:+.2f}px")
                    self._last_announced_dir = direction
                    try:
                        import winsound
                        if direction == "APROXIMANDO":
                            winsound.Beep(1400, 80)
                        elif direction == "DISTANCIANDO":
                            winsound.Beep(600, 80)
                    except Exception:
                        pass

                # Painéis auxiliares
                fps = self._update_fps(t0)
                mask_vis = cv2.cvtColor(combined if cnt is not None else mask_fg, cv2.COLOR_GRAY2BGR)
                put_text(mask_vis, "Mascara (Movimento ∩ Pele)", (10, 20))
                cv2.imshow("Mascara", mask_vis)

                info = f"Δarea={delta_pct:+.1f}%  flow={flow_rad:+.2f}px  FPS={fps:.1f}"
                draw_status_bar(overlay, direction, info, color=color_for_direction(direction))
                cv2.imshow("Monitor", overlay)

            key = cv2.waitKey(self.play_delay) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('p'):
                self.paused = not self.paused
            elif key == ord('r'):
                self.bg = cv2.createBackgroundSubtractorMOG2(history=600, varThreshold=24, detectShadows=False)
                self.prev_area_ema = None
                self.prev_gray = None
                self._last_dir = "ESTAVEL"
                self._stable_dir = "ESTAVEL"
                self._state_count = 0
                self._warmup_frames = 60
                self.centroid_trail.clear()
                self._last_announced_dir = "ESTAVEL"
                print("Modelo de fundo reiniciado.")

        self.cap.release()
        cv2.destroyAllWindows()


# -------------------- CLI --------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Detector de aproximação/distanciamento da mão (precisão: área + fluxo).")
    ap.add_argument("--source", type=str, default="0",
                    help="Índice da câmera (ex.: 0) ou caminho de vídeo (ex.: video.mp4).")
    ap.add_argument("--min-area", type=int, default=3000,
                    help="Área mínima do contorno para considerar mão.")
    ap.add_argument("--approach-threshold", type=float, default=10.0,
                    help="Variação %% na EMA da área para votar aproximando/recuando.")
    ap.add_argument("--flow-threshold", type=float, default=0.35,
                    help="Fluxo radial (px/frame) para votar aproximando/recuando.")
    ap.add_argument("--ema-alpha", type=float, default=0.25,
                    help="Alpha da EMA da área (0-1).")
    ap.add_argument("--scale", type=float, default=1.0, help="Escala de exibição (ex.: 0.75).")
    return ap


def main():
    ap = build_argparser()
    args = ap.parse_args()

    src: Union[str, int]
    if args.source.isdigit() and len(args.source) < 3:
        src = int(args.source)
    else:
        src = args.source

    det = HandMotionDetectorPro(
        source=src,
        min_area=args.min_area,
        approach_threshold_pct=args.approach_threshold,
        flow_threshold_px=args.flow_threshold,
        ema_alpha=args.ema_alpha,
        display_scale=args.scale,
    )
    print("[Controles] q/ESC: sair | p: pausar | r: reset BG")
    det.loop()


if __name__ == "__main__":
    main()
