import cv2
import numpy as np
import time

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

BOX_W = 220
BOX_H = 140

WARNING_THRESH_NORM = 0.12  
DANGER_THRESH_NORM = 0.035  
YCbCr_MIN = np.array((0, 133, 77))
YCbCr_MAX = np.array((255, 173, 127))

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

FONT = cv2.FONT_HERSHEY_SIMPLEX

def find_largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 2000:  # too small: noise
        return None
    return largest


def fingertip_from_defects(cnt, defects):
    if defects is None:
        return []
    points = []
    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]
        start = tuple(cnt[s][0])
        end = tuple(cnt[e][0])
        far = tuple(cnt[f][0])
        points.append(start)
        points.append(end)
    unique = list({p for p in points})
    unique.sort(key=lambda p: p[1])
    return unique


def point_to_rect_distance(pt, rect):
    x, y, w, h = rect
    px, py = pt
    rx1, ry1 = x, y
    rx2, ry2 = x + w, y + h
    dx = max(rx1 - px, 0, px - rx2)
    dy = max(ry1 - py, 0, py - ry2)
    return np.hypot(dx, dy)


def contour_to_rect_distance(cnt, rect):
    pts = cnt.reshape(-1, 2)
    dists = [point_to_rect_distance(tuple(p), rect) for p in pts]
    return min(dists) if dists else float('inf')

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print('ERROR: Cannot open webcam')
        return

    diag = np.hypot(FRAME_WIDTH, FRAME_HEIGHT)
    warning_thresh_px = WARNING_THRESH_NORM * diag
    danger_thresh_px = DANGER_THRESH_NORM * diag
    rect_x = (FRAME_WIDTH - BOX_W) // 2
    rect_y = (FRAME_HEIGHT - BOX_H) // 2
    rect = (rect_x, rect_y, BOX_W, BOX_H)

    prev_time = time.time()
    fps = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        frame_blur = cv2.GaussianBlur(frame, (7, 7), 0)

        ycrcb = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, YCbCr_MIN, YCbCr_MAX)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL, iterations=1)
        mask = cv2.dilate(mask, KERNEL, iterations=1)
        cnt = find_largest_contour(mask)

        state = 'SAFE'
        min_dist = float('inf')
        fingertip_used = None

        if cnt is not None:
            cv2.drawContours(frame, [cnt], -1, (200, 200, 200), 1)
            hull = cv2.convexHull(cnt, returnPoints=True)
            hull_idx = cv2.convexHull(cnt, returnPoints=False)
            if hull_idx is not None and len(hull_idx) > 2:
                defects = cv2.convexityDefects(cnt, hull_idx)
            else:
                defects = None

            fingers = fingertip_from_defects(cnt, defects)
            if not fingers:
                topmost = tuple(cnt[cnt[:, :, 1].argmin()][0])
                fingers = [topmost]
            fingertip = fingers[0]
            fingertip_used = fingertip
            min_dist = contour_to_rect_distance(cnt, rect)
            fingertip_dist = point_to_rect_distance(fingertip, rect)
            d = fingertip_dist
            cv2.circle(frame, fingertip, 8, (255, 255, 255), -1)
            cv2.putText(frame, f'FP dist: {d:.1f}px', (10, FRAME_HEIGHT - 40), FONT, 0.6, (255, 255, 255), 2)
            if d <= danger_thresh_px:
                state = 'DANGER'
            elif d <= warning_thresh_px:
                state = 'WARNING'
            else:
                state = 'SAFE'

        else:
            state = 'SAFE'

        color = (0, 255, 0)  
        if state == 'WARNING':
            color = (0, 200, 255)  
        elif state == 'DANGER':
            color = (0, 0, 255) 

        x, y, w, h = rect
        overlay = frame.copy()
        alpha = 0.15
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        cv2.putText(frame, f'STATE: {state}', (10, 30), FONT, 0.9, color, 2)

        if state == 'DANGER':
            cv2.putText(frame, 'DANGER DANGER', (FRAME_WIDTH // 8, FRAME_HEIGHT // 2), FONT, 2.0, (0, 0, 255), 4)

        cur_time = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, cur_time - prev_time)) if prev_time else 0
        prev_time = cur_time
        cv2.putText(frame, f'FPS: {fps:.1f}', (FRAME_WIDTH - 120, 30), FONT, 0.7, (255, 255, 255), 2)
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        mask_small = cv2.resize(mask_bgr, (FRAME_WIDTH // 3, FRAME_HEIGHT // 3))
        frame[0:FRAME_HEIGHT // 3, FRAME_WIDTH - FRAME_WIDTH // 3:FRAME_WIDTH] = mask_small

        cv2.imshow('Hand Boundary POC', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
