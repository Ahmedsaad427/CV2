"""
eye_keyboard_pyqt_calibrated_fixed_v2.py

نسخة مُعدَّلة — إزالة تحميل القوائم وميزة المعايرة، وإصلاح عرض العربي
- تمت إزالة أزرار تحميل القوائم وزر المعايرة
- نصٌ منطقي (logical) يُخزن داخل typed_text كما هو
- عند رسم النص العربي نستخدم arabic_reshaper + python-bidi (إن توفّرا) لعرض متصل وصحيح
- حماية إضافية أثناء الرسم
- إصلاحات محسّنة للنص العربي:
  * كشف تلقائي للنص العربي
  * معالجة صحيحة للاتجاه ثنائي الاتجاه (RTL/LTR)
  * reshaping محسّن للحروف العربية
  * خطوط محسّنة للعربية مع antialiasing
  * معالجة أفضل للنص المختلط (عربي-إنجليزي)

تشغيل:
    pip install opencv-python mediapipe PyQt5 numpy arabic-reshaper python-bidi
    python eye_keyboard_pyqt_calibrated_fixed_v2.py
"""
import sys
import time
import threading
import queue
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

from PyQt5 import QtCore, QtGui, QtWidgets

# محاولة اختياريّة لاستيراد أدوات تشكيل العربية
try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    ARABIC_SUPPORT = True
except ImportError:
    ARABIC_SUPPORT = False
    print("Warning: arabic_reshaper/python-bidi not installed. Arabic shaping for labels and display may be limited.")
except Exception as e:
    ARABIC_SUPPORT = False
    print(f"Warning: Error importing Arabic libraries: {e}. Arabic shaping for labels and display may be limited.")

# -------------------------
# إعدادات قابلة للتعديل
# -------------------------
CAM_WIDTH = 640
CAM_HEIGHT = 480
PROCESS_W = 320
PROCESS_H = 240
FPS = 15

BLINK_THRESHOLD = 4.0
BLINK_FRAMES_TO_CONFIRM = 4

DWELL_FRAMES_REQUIRED = 12
LONG_DWELL_MULT = 2
SELECTION_DEBOUNCE = 0.5

# Application paths
import os
APP_DATA_DIR = os.path.join(os.path.expanduser('~'), '.eye_tracker')
CALIBRATION_FILE = os.path.join(APP_DATA_DIR, 'calibration.json')

# Create app data directory if it doesn't exist
if not os.path.exists(APP_DATA_DIR):
    os.makedirs(APP_DATA_DIR, exist_ok=True)

# واجهة
WINDOW_W = 1100
WINDOW_H = 700

KB_ORIGIN_X = 40
KB_ORIGIN_Y = 220
KEY_W = 90
KEY_H = 70
KEY_MARGIN = 10

# -------------------------
# قوائم كلمات افتراضية (محلية)
# -------------------------
DEFAULT_EN = ['the','there','their','this','that','hello','help','have','home','how','is','in','it','item','data','dog','drive','model','machine','learning','eye','keyboard','suggest']
DEFAULT_AR = ['السلام','عليكم','مرحبا','اهلا','كيف','حالتك','شكرا','نعم','لا','من','الى','اليوم','غدا','عمل','بيانات','مشروع','تفاصيل']

EN_WORDS = DEFAULT_EN[:]
AR_WORDS = DEFAULT_AR[:]

# -------------------------
# حالة مشتركة و صف preview
# -------------------------
frame_q = queue.Queue(maxsize=2)
landmark_state = {
    'lratio': 0.0,
    'rratio': 0.0,
    'blink': False,
    'gx': 0.5,
    'gy': 0.5,
    'ts': time.time()
}
state_lock = threading.Lock()
stop_event = threading.Event()

# -------------------------
# خيط الكاميرا + FaceMesh
# -------------------------
def camera_thread():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    
    # Use improved MediaPipe Face Mesh with iris refinement enabled
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,  # Enable refined landmarks for better eye and iris detection
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as fm:
        blink_counter = 0
        prev_landmarks = None  # Store previous landmarks for smoothing
        smoothing_factor = 0.3  # Adjust for more/less smoothing (0-1)
        
        # Calibration variables
        calibration_data = []
        calibration_points = 5  # Number of points to use for calibration
        is_calibrated = False
        gaze_mapping = None
        
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Save frame for preview (non-blocking)
            try:
                if frame_q.full():
                    _ = frame_q.get_nowait()
                frame_q.put_nowait(frame.copy())
            except queue.Full:
                pass

            # Process smaller version to reduce load
            try:
                small = cv2.resize(frame, (PROCESS_W, PROCESS_H))
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                res = fm.process(rgb)
            except Exception as e:
                with state_lock:
                    landmark_state['blink'] = False
                    landmark_state['ts'] = time.time()
                    landmark_state['error'] = str(e)
                time.sleep(1.0 / FPS)
                continue

            if not res.multi_face_landmarks:
                with state_lock:
                    landmark_state['blink'] = False
                    landmark_state['ts'] = time.time()
                    landmark_state['face_detected'] = False
                time.sleep(1.0 / FPS)
                continue
            
            with state_lock:
                landmark_state['face_detected'] = True

            fl = res.multi_face_landmarks[0]
            h, w, _ = small.shape

            # Enhanced eye landmark indices for better accuracy
            # Left eye landmarks (including iris landmarks when available)
            left_eye_contour = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
            left_iris = [474, 475, 476, 477]  # Iris landmarks (available with refine_landmarks=True)
            
            # Right eye landmarks (including iris landmarks when available)
            right_eye_contour = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
            right_iris = [469, 470, 471, 472]  # Iris landmarks
            
            # Helper function to get point coordinates
            def pt(i):
                lm = fl.landmark[i]
                return np.array([lm.x * w, lm.y * h])
            
            # Get eye contour points
            left_contour = [pt(i) for i in left_eye_contour]
            right_contour = [pt(i) for i in right_eye_contour]
            
            # Get iris points if available (with refine_landmarks=True)
            try:
                left_iris_pts = [pt(i) for i in left_iris]
                right_iris_pts = [pt(i) for i in right_iris]
                has_iris_data = True
            except:
                has_iris_data = False
            
            # Improved eye aspect ratio calculation
            def eye_aspect_ratio(eye_pts):
                # Vertical eye landmarks (top, bottom)
                v1 = np.linalg.norm(eye_pts[1] - eye_pts[8])
                v2 = np.linalg.norm(eye_pts[2] - eye_pts[7])
                v3 = np.linalg.norm(eye_pts[3] - eye_pts[6])
                
                # Horizontal eye landmark distance
                h = np.linalg.norm(eye_pts[0] - eye_pts[9])
                
                # Return eye aspect ratio
                return (v1 + v2 + v3) / (3.0 * h + 1e-6)
            
            # Calculate eye aspect ratios
            left_ear = eye_aspect_ratio(left_contour)
            right_ear = eye_aspect_ratio(right_contour)
            
            # Improved gaze estimation using iris if available
            if has_iris_data:
                # Use iris center for more accurate gaze tracking
                left_iris_center = np.mean(left_iris_pts, axis=0)
                right_iris_center = np.mean(right_iris_pts, axis=0)
                
                # Calculate relative positions of iris within eye contour
                left_eye_center = np.mean(left_contour, axis=0)
                right_eye_center = np.mean(right_contour, axis=0)
                
                # Use iris position relative to eye center for gaze direction
                gaze_left = left_iris_center - left_eye_center
                gaze_right = right_iris_center - right_eye_center
                
                # Normalize by eye width
                left_eye_width = np.linalg.norm(left_contour[0] - left_contour[8])
                right_eye_width = np.linalg.norm(right_contour[0] - right_contour[8])
                
                gaze_left_norm = gaze_left / (left_eye_width + 1e-6)
                gaze_right_norm = gaze_right / (right_eye_width + 1e-6)
                
                # Combine both eyes' gaze directions
                gaze_combined = (gaze_left_norm + gaze_right_norm) / 2.0
                
                # Convert to screen coordinates with improved mapping
                # This is a simple linear mapping that can be improved with calibration
                gx_raw = 0.5 + gaze_combined[0] * 1.5  # Adjust multiplier for sensitivity
                gy_raw = 0.5 + gaze_combined[1] * 1.5  # Adjust multiplier for sensitivity
            else:
                # Fallback to traditional method if iris detection fails
                left_center = np.mean(left_contour, axis=0)
                right_center = np.mean(right_contour, axis=0)
                center = (left_center + right_center) / 2.0
                gx_raw = center[0] / w
                gy_raw = center[1] / h
            
            # Apply smoothing with previous gaze position
            if prev_landmarks is not None:
                gx_raw = smoothing_factor * gx_raw + (1 - smoothing_factor) * prev_landmarks['gx_raw']
                gy_raw = smoothing_factor * gy_raw + (1 - smoothing_factor) * prev_landmarks['gy_raw']
            
            # Clip values to valid range
            gx = np.clip(gx_raw, 0.0, 1.0)
            gy = np.clip(gy_raw, 0.0, 1.0)
            
            # Improved blink detection using eye aspect ratio
            blink_now = (left_ear < 0.2 and right_ear < 0.2)  # Lower threshold for more sensitivity
            
            if blink_now:
                blink_counter += 1
            else:
                blink_counter = max(0, blink_counter - 0.5)  # Gradual decrease for smoother detection
            
            blink_confirm = blink_counter >= BLINK_FRAMES_TO_CONFIRM
            
            # Store current landmarks for next frame smoothing
            prev_landmarks = {
                'gx_raw': gx_raw,
                'gy_raw': gy_raw,
                'left_ear': left_ear,
                'right_ear': right_ear
            }
            
            # Update shared state
            with state_lock:
                landmark_state['lratio'] = left_ear
                landmark_state['rratio'] = right_ear
                landmark_state['blink'] = blink_confirm
                landmark_state['gx'] = gx
                landmark_state['gy'] = gy
                landmark_state['has_iris'] = has_iris_data
                landmark_state['ts'] = time.time()
            
            # Maintain frame rate
            time.sleep(1.0 / FPS)
    
    # Clean up
    cap.release()

# -------------------------
# دوال مساعدة للنص العربي
# -------------------------
def contains_arabic(text):
    """Check if text contains Arabic characters"""
    if not text or not isinstance(text, str):
        return False
    return any('\u0600' <= char <= '\u06FF' for char in text)

def is_arabic_dominant(text):
    """Check if text is predominantly Arabic"""
    if not text or not isinstance(text, str):
        return False
    arabic_count = sum(1 for char in text if '\u0600' <= char <= '\u06FF')
    return arabic_count > len(text) / 2

# -------------------------
# reshaper للـ labels ولفعرض النص (آمن)
# -------------------------
def reshape_for_label(s):
    """Reshape Arabic text for individual key labels"""
    try:
        if s is None or not isinstance(s, str):
            return str(s) if s is not None else ""
        if s == "":
            return s
        
        # Only reshape if it's Arabic text and we have support
        if ARABIC_SUPPORT and contains_arabic(s):
            try:
                reshaped = arabic_reshaper.reshape(s)
                return get_display(reshaped)
            except Exception:
                return s
        return s
    except Exception:
        return str(s)

def reshape_for_display_full(s):
    """Reshape Arabic text for full text display with proper bidirectional handling"""
    try:
        if s is None or not isinstance(s, str):
            return str(s) if s is not None else ""
        if s == "":
            return s
        
        # Only reshape if it's Arabic text and we have support
        if ARABIC_SUPPORT and contains_arabic(s):
            try:
                reshaped = arabic_reshaper.reshape(s)
                return get_display(reshaped)
            except Exception:
                return s
        return s
    except Exception:
        return str(s)

# -------------------------
# تخطيطات (4x10) - الصف الأول أرقام
# -------------------------
LANG_TOGGLE_LABEL = 'LANG'

EN_LAYOUT = [
    ['1','2','3','4','5','6','7','8','9','0'],
    ['Q','W','E','R','T','Y','U','I','O','P'],
    ['A','S','D','F','G','H','J','K','L','DEL'],
    ['Z','X','C','V','B','N','M','SPACE',LANG_TOGGLE_LABEL,'.']
]

AR_LAYOUT = [
    ['١','٢','٣','٤','٥','٦','٧','٨','٩','٠'],
    ['ض','ص','ث','ق','ف','غ','ع','ه','خ','ح'],
    ['ج','د','ش','س','ي','ب','ل','ا','ت','DEL'],
    ['ن','م','ك','ط','ئ','ء','ؤ','SPACE',LANG_TOGGLE_LABEL,'.']
]

# -------------------------
# الواجهة الرئيسية — مُبسّطة
# -------------------------
class KeyboardWidget(QtWidgets.QWidget):
    selection_made = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Eye Keyboard - Arabic Fix v2")
        self.setGeometry(100, 50, WINDOW_W, WINDOW_H)
        self.setMouseTracking(True)

        # حالة
        self.active_lang = 'en'
        self.num_rows = 4
        self.num_cols = 10
        self.num_keys = self.num_rows * self.num_cols
        self.dwell_counts = [0] * self.num_keys
        self.typed_text = ""   # نحفظ النص بالترتيب المنطقي
        self.suggestions = []
        self.last_selection_time = 0.0
        self.sugg_dwell = 0

        self.focused_key = None
        self.sugg_focus = None
        
        # Calibration state
        self.calibration_mode = False
        self.calibration_points = [
            (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),
            (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),
            (0.1, 0.9), (0.5, 0.9), (0.9, 0.9)
        ]
        self.current_calibration_point = 0
        self.calibration_data = []
        self.calibration_dwell_count = 0
        self.calibration_complete = False
        
        # Load calibration data if available
        calibration_loaded = self.load_calibration()
        if calibration_loaded:
            print("Loaded calibration data from file")
        else:
            print("No calibration data found, using default settings")

        # شغل خيط الكاميرا
        self.camera_thread = threading.Thread(target=camera_thread, daemon=True)
        self.camera_thread.start()

        # مؤقت تحديث
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_state)
        self.timer.start(int(1000 / FPS))

        # اختيار خط يدعم العربية إن أمكن
        font_db = QtGui.QFontDatabase()
        preferred = None
        # ترتيب الأولوية للخطوط العربية
        arabic_fonts = ["Amiri", "Noto Naskh Arabic", "Scheherazade", "Tahoma", "Arial", "Segoe UI"]
        for fam in arabic_fonts:
            if fam in font_db.families():
                preferred = fam
                break
        if preferred is None:
            preferred = QtGui.QFont().defaultFamily()
        
        self.base_font_family = preferred
        self.font_big = QtGui.QFont(self.base_font_family, 20)
        self.font_med = QtGui.QFont(self.base_font_family, 14)
        self.font_small = QtGui.QFont(self.base_font_family, 12)
        
        # تحسين الخطوط للعربية
        if self.active_lang == 'ar':
            self.font_big.setStyleStrategy(QtGui.QFont.PreferAntialias)
            self.font_med.setStyleStrategy(QtGui.QFont.PreferAntialias)

        # زر تبديل اللغة فقط
        self.btn_lang = QtWidgets.QPushButton("Toggle LANG", self)
        self.btn_lang.setGeometry(WINDOW_W - 220, 20, 180, 40)
        self.btn_lang.clicked.connect(self.toggle_lang)

        # ضبط اتجاه الواجهة مبدئيًا لLTR
        self.setLayoutDirection(QtCore.Qt.LeftToRight)

    def toggle_lang(self):
        self.active_lang = 'ar' if self.active_lang == 'en' else 'en'
        
        # ضبط اتجاه الواجهة
        if self.active_lang == 'ar':
            self.setLayoutDirection(QtCore.Qt.RightToLeft)
            # تحسين الخطوط للعربية
            self.font_big.setStyleStrategy(QtGui.QFont.PreferAntialias)
            self.font_med.setStyleStrategy(QtGui.QFont.PreferAntialias)
        else:
            self.setLayoutDirection(QtCore.Qt.LeftToRight)
            # إعادة تعيين الخطوط للإنجليزية
            self.font_big.setStyleStrategy(QtGui.QFont.PreferDefault)
            self.font_med.setStyleStrategy(QtGui.QFont.PreferDefault)
        
        # فور تبديل اللغة، نطلب إعادة رسم لكي يظهر النص بالشكل المطلوب
        self.update()

    # -------------------------
    # تطبيق مفتاح (آمن)
    # -------------------------
    def apply_label(self, label):
        print(f"Apply label called with: {label}, Active language: {self.active_lang}, ARABIC_SUPPORT: {ARABIC_SUPPORT}")
        try:
            if label is None:
                return
            if not isinstance(label, str):
                label = str(label)
        except Exception:
            label = str(label)

        if label == 'DEL':
            if self.typed_text:
                try:
                    self.typed_text = self.typed_text[:-1]
                    print(f"Deleted character, Current text: {self.typed_text}")
                except Exception:
                    self.typed_text = ""
        elif label == 'SPACE':
            self.typed_text += ' '
            print(f"Added space, Current text: {self.typed_text}")
        elif label == LANG_TOGGLE_LABEL:
            old_lang = self.active_lang
            self.toggle_lang()
            print(f"Language toggled from {old_lang} to {self.active_lang}")
        else:
            # نضيف الحرف بالترتيب المنطقي
            try:
                # معالجة خاصة للأحرف العربية
                if self.active_lang == 'ar':
                    # نضيف الحرف العربي كما هو دون تغيير
                    # لأن العرض سيتم معالجته لاحقًا بواسطة reshape_for_display_full
                    self.typed_text += label
                    print(f"Added Arabic character: {label}, Unicode: {ord(label)}, Current text: {self.typed_text}")
                else:
                    # للأحرف الإنجليزية والرموز الأخرى
                    self.typed_text += label
                    print(f"Added English character: {label}, Current text: {self.typed_text}")
            except Exception as e:
                print(f"Error adding character: {e}")
                self.typed_text = (self.typed_text or "") + str(label)
        # force redraw
        self.update()

    # -------------------------
    # تجربة الماوس للكتابة اليدوية
    # -------------------------
    def mousePressEvent(self, ev):
        # Handle clicks in calibration mode
        if self.calibration_mode:
            # Check for cancel button click
            cancel_rect = QtCore.QRect(WINDOW_W - 100, WINDOW_H - 50, 80, 30)
            if cancel_rect.contains(ev.pos()):
                # Exit calibration mode
                self.calibration_mode = False
                self.current_calibration_point = 0
                self.calibration_dwell_count = 0
                self.update()
                return
            return  # Ignore other clicks in calibration mode
            
        x = ev.x(); y = ev.y()
        
        # Handle calibration button click (add this before keyboard handling)
        calibrate_button_rect = QtCore.QRect(WINDOW_W - 120, 120, 50, 30)
        if calibrate_button_rect.contains(ev.pos()):
            self.start_calibration()
            return
            
        # Handle reset calibration button click
        reset_button_rect = QtCore.QRect(self.width() - 120, 110, 110, 40)
        if reset_button_rect.contains(QtCore.QPoint(x, y)):
            self.reset_calibration_with_confirmation()
            return
            
        rel_x = x - KB_ORIGIN_X
        rel_y = y - KB_ORIGIN_Y
        col = int(rel_x // (KEY_W + KEY_MARGIN))
        row = int(rel_y // (KEY_H + KEY_MARGIN))
        if 0 <= col < self.num_cols and 0 <= row < self.num_rows:
            layout = EN_LAYOUT if self.active_lang == 'en' else AR_LAYOUT
            label = layout[row][col]
            self.apply_label(label)
            idx = row*self.num_cols + col
            if 0 <= idx < len(self.dwell_counts):
                self.dwell_counts[idx] = 0
            self.last_selection_time = time.time()
        super().mousePressEvent(ev)

    # -------------------------
    # رسم الواجهة — نطبّق reshaping على العرض فقط
    # -------------------------
    def paintEvent(self, event):
        qp = QtGui.QPainter(self)
        qp.fillRect(self.rect(), QtGui.QColor(30, 30, 30))
        
        # Check if we're in calibration mode
        if self.calibration_mode:
            self.draw_calibration_screen(qp)
            return
            
        # Draw reset calibration button
        reset_button_rect = QtCore.QRect(self.width() - 120, 110, 110, 40)
        qp.setBrush(QtGui.QColor(180, 50, 50))
        qp.setPen(QtGui.QColor(255, 255, 255))
        qp.drawRect(reset_button_rect)
        qp.drawText(reset_button_rect, QtCore.Qt.AlignCenter, "Reset Calibration")
        
        # Draw calibration status indicator
        status_rect = QtCore.QRect(self.width() - 120, 160, 110, 30)
        if hasattr(self, 'calibration_model') and self.calibration_complete:
            # Get quality score if available
            quality_score = self.calibration_model.get('quality_score', 0)
            
            # Color based on quality score
            if quality_score > 80:
                status_color = QtGui.QColor(50, 200, 50)  # Green for good
            elif quality_score > 50:
                status_color = QtGui.QColor(200, 200, 50)  # Yellow for medium
            else:
                status_color = QtGui.QColor(200, 100, 50)  # Orange for poor
                
            status_text = f"Calibrated {quality_score:.0f}%"
        else:
            status_color = QtGui.QColor(200, 50, 50)  # Red for inactive
            status_text = "Uncalibrated"
        
        qp.setBrush(status_color)
        qp.setPen(QtGui.QColor(0, 0, 0))
        qp.drawRect(status_rect)
        qp.drawText(status_rect, QtCore.Qt.AlignCenter, status_text)

        # لوحة النص
        board_rect = QtCore.QRect(40, 80, WINDOW_W - 360, 140)
        qp.setBrush(QtGui.QColor(245, 245, 245))
        qp.setPen(QtGui.QColor(200, 200, 200))
        qp.drawRect(board_rect)
        qp.setFont(self.font_big)

        # إعداد النص للعرض
        try:
            text_to_show = self.typed_text if self.typed_text is not None else ""
            print(f"Displaying text: '{text_to_show}', Contains Arabic: {contains_arabic(text_to_show)}")
            
            if text_to_show and contains_arabic(text_to_show):
                # النص يحتوي على العربية - استخدام QTextDocument مع RTL
                display_text = reshape_for_display_full(text_to_show)
                print(f"Reshaped text for display: '{display_text}'")
                
                # استخدام QTextDocument مع اتجاه RTL للعربية
                doc = QtGui.QTextDocument()
                opt = QtGui.QTextOption()
                opt.setWrapMode(QtGui.QTextOption.WordWrap)
                opt.setTextDirection(QtCore.Qt.RightToLeft)
                doc.setDefaultTextOption(opt)
                doc.setDefaultFont(self.font_big)
                doc.setPlainText(display_text)
                
                # رسم النص مع QTextDocument للتعامل الصحيح مع RTL
                rectf = QtCore.QRectF(board_rect.adjusted(8, 8, -8, -8))
                doc.drawContents(qp, rectf)
            else:
                # النص إنجليزي أو فارغ
                qp.setPen(QtGui.QColor(0, 0, 0))
                if not isinstance(text_to_show, str):
                    text_to_show = str(text_to_show)
                
                # تحديد اتجاه النص بناءً على اللغة النشطة
                text_flags = QtCore.Qt.AlignVCenter | QtCore.Qt.TextWordWrap
                if self.active_lang == 'ar':
                    text_flags |= QtCore.Qt.AlignRight
                else:
                    text_flags |= QtCore.Qt.AlignLeft
                
                qp.drawText(board_rect.adjusted(8, 8, -8, -8), text_flags, text_to_show)
        except Exception as e:
            # fallback بسيط في حالة حدوث خطأ
            try:
                qp.setPen(QtGui.QColor(0,0,0))
                fallback_text = str(self.typed_text) if self.typed_text is not None else ""
                text_flags = QtCore.Qt.AlignVCenter | QtCore.Qt.TextWordWrap
                if self.active_lang == 'ar':
                    text_flags |= QtCore.Qt.AlignRight
                else:
                    text_flags |= QtCore.Qt.AlignLeft
                
                qp.drawText(board_rect.adjusted(8,8,-8,-8), text_flags, fallback_text)
            except Exception:
                pass

        # رسم الكيبورد (4x10) — مفاتيح
        layout = EN_LAYOUT if self.active_lang == 'en' else AR_LAYOUT
        for row in range(self.num_rows):
            for col in range(self.num_cols):
                idx = row * self.num_cols + col
                x = KB_ORIGIN_X + col * (KEY_W + KEY_MARGIN)
                y = KB_ORIGIN_Y + row * (KEY_H + KEY_MARGIN)
                key_rect = QtCore.QRect(x, y, KEY_W, KEY_H)

                try:
                    if self.focused_key == idx:
                        qp.setBrush(QtGui.QColor(120, 180, 70))
                        qp.setPen(QtGui.QPen(QtGui.QColor(120, 180, 70), 2))
                    else:
                        qp.setBrush(QtGui.QColor(60, 110, 180))
                        qp.setPen(QtGui.QPen(QtGui.QColor(60, 110, 180), 2))
                    qp.drawRoundedRect(key_rect, 6, 6)

                    label = layout[row][col]
                    label_draw = label if isinstance(label, str) else str(label)
                    
                    # معالجة خاصة للنص العربي
                    if self.active_lang == 'ar' and label_draw not in ('DEL', 'SPACE', LANG_TOGGLE_LABEL, '.'):
                        if ARABIC_SUPPORT:
                            # reshaping للعرض الصحيح
                            label_draw = reshape_for_label(label_draw)
                        # استخدام خط أكبر للنص العربي لتحسين الوضوح
                        qp.setFont(self.font_big)
                    else:
                        qp.setFont(self.font_med)
                    
                    qp.setPen(QtGui.QColor(255,255,255))
                    qp.drawText(key_rect, QtCore.Qt.AlignCenter, label_draw)

                    # شريط تقدم dwell
                    if self.dwell_counts[idx] > 0:
                        prog_w = int((self.dwell_counts[idx] / DWELL_FRAMES_REQUIRED) * KEY_W)
                        prog_w = max(0, min(KEY_W, prog_w))
                        qp.setBrush(QtGui.QColor(0, 200, 0))
                        qp.setPen(QtGui.QColor(0, 200, 0))
                        qp.drawRect(x, y + KEY_H - 8, prog_w, 8)
                except Exception:
                    pass

        # معاينة الكاميرا
        try:
            if not frame_q.empty():
                frame = frame_q.queue[-1]
                preview = cv2.resize(frame, (220, 150))
                preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                h, w, ch = preview.shape
                bytes_per_line = ch * w
                qimg = QtGui.QImage(preview.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
                qp.drawImage(WINDOW_W - 240, 20, qimg)
                
                # Draw face detection status indicator
                with state_lock:
                    face_detected = landmark_state.get('face_detected', False)
                
                status_rect = QtCore.QRect(WINDOW_W - 240 + 5, 25, 15, 15)
                if face_detected:
                    qp.setBrush(QtGui.QColor(0, 255, 0))  # Green for detected
                else:
                    qp.setBrush(QtGui.QColor(255, 0, 0))  # Red for not detected
                
                qp.setPen(QtCore.Qt.NoPen)
                qp.drawEllipse(status_rect)
        except Exception:
            pass

        # نقطة النظر
        with state_lock:
            gx = landmark_state.get('gx', 0.5)
            gy = landmark_state.get('gy', 0.5)
            blink_state = landmark_state.get('blink', False)
        try:
            draw_x = int(gx * WINDOW_W)
            draw_y = int(gy * WINDOW_H)
            qp.setBrush(QtGui.QColor(255, 0, 0))
            qp.drawEllipse(draw_x - 6, draw_y - 6, 12, 12)
        except Exception:
            draw_x, draw_y = 0, 0

        # overlay تشخيصي
        qp.setPen(QtGui.QColor(200, 200, 200))
        qp.setFont(self.font_small)
        dbg_x = 10
        dbg_y = WINDOW_H - 110
        try:
            dwell_focused = self.dwell_counts[self.focused_key] if self.focused_key is not None else 0
        except Exception:
            dwell_focused = 0
        try:
            qp.drawText(dbg_x, dbg_y, f"gaze: ({gx:.3f},{gy:.3f})  screen: ({draw_x},{draw_y})")
            qp.drawText(dbg_x, dbg_y + 18, f"blink: {blink_state}  focused_key: {self.focused_key}  dwell_focused: {dwell_focused}")
            qp.drawText(dbg_x, dbg_y + 36, f"lang: {self.active_lang}  suggestions: {len(self.suggestions)}")
        except Exception:
            pass
            
    def draw_calibration_screen(self, qp):
        """Draw the calibration screen"""
        # Fill background
        qp.fillRect(self.rect(), QtGui.QColor(40, 40, 40))
        
        # Draw instructions
        qp.setPen(QtGui.QColor(255, 255, 255))
        qp.setFont(self.font_big)
        instruction_text = "Look at the red dot and hold your gaze until it turns green"
        qp.drawText(QtCore.QRect(50, 50, WINDOW_W - 100, 50), QtCore.Qt.AlignCenter, instruction_text)
        
        # Draw progress text
        progress_text = f"Calibration Progress: {self.current_calibration_point + 1}/{len(self.calibration_points)}"
        qp.drawText(QtCore.QRect(50, 100, WINDOW_W - 100, 30), QtCore.Qt.AlignCenter, progress_text)
        
        # Draw current calibration point
        if self.current_calibration_point < len(self.calibration_points):
            point = self.calibration_points[self.current_calibration_point]
            x = int(point[0] * WINDOW_W)
            y = int(point[1] * WINDOW_H)
            
            # Draw target circle
            target_radius = 15
            
            # Change color based on dwell progress
            if self.calibration_dwell_count > 0:
                # Calculate color transition from red to green
                progress = min(1.0, self.calibration_dwell_count / 30.0)  # 30 frames for full calibration
                r = int(255 * (1 - progress))
                g = int(255 * progress)
                qp.setBrush(QtGui.QColor(r, g, 0))
            else:
                qp.setBrush(QtGui.QColor(255, 0, 0))  # Red
                
            qp.setPen(QtCore.Qt.NoPen)
            qp.drawEllipse(x - target_radius, y - target_radius, target_radius * 2, target_radius * 2)
            
            # Draw inner dot
            qp.setBrush(QtGui.QColor(255, 255, 255))
            qp.drawEllipse(x - 3, y - 3, 6, 6)
        
        # Draw cancel button
        cancel_rect = QtCore.QRect(WINDOW_W - 100, WINDOW_H - 50, 80, 30)
        qp.setBrush(QtGui.QColor(200, 0, 0))
        qp.setPen(QtGui.QColor(255, 255, 255))
        qp.drawRect(cancel_rect)
        qp.drawText(cancel_rect, QtCore.Qt.AlignCenter, "Cancel")

    # -------------------------
    # الحلقة الرئيسية (gaze -> focus -> dwell -> selection)
    # -------------------------
    def update_state(self):
        with state_lock:
            ls = landmark_state.copy()
            face_detected = ls.get('face_detected', True)  # Default to True for backward compatibility
            has_iris = ls.get('has_iris', False)  # Check if iris detection is available

        # Skip processing if face is not detected
        if not face_detected:
            self.focused_key = None
            for i in range(self.num_keys):
                self.dwell_counts[i] = 0
            self.update()
            return

        # Get raw gaze coordinates
        gx_raw = ls.get('gx', 0.5)
        gy_raw = ls.get('gy', 0.5)
        
        # Apply calibration if available
        if hasattr(self, 'calibration_model') and self.calibration_complete:
            gx_screen, gy_screen = self.apply_calibration(gx_raw, gy_raw)
        else:
            gx_screen, gy_screen = gx_raw, gy_raw
        
        # Apply smoothing for more stable gaze
        if hasattr(self, 'prev_gx') and hasattr(self, 'prev_gy'):
            # Adjust weight based on iris detection quality
            weight = 0.7 if has_iris else 0.5
            gx_screen = weight * gx_screen + (1 - weight) * self.prev_gx
            gy_screen = weight * gy_screen + (1 - weight) * self.prev_gy
        
        # Store current position for next frame
        self.prev_gx = gx_screen
        self.prev_gy = gy_screen

        gaze_x = int(gx_screen * WINDOW_W)
        gaze_y = int(gy_screen * WINDOW_H)
        
        # Check if we're in calibration mode
        if self.calibration_mode:
            self.handle_calibration(gaze_x, gaze_y, ls.get('blink', False))
            return

        # تحديد المفتاح المركّز
        rel_x = gaze_x - KB_ORIGIN_X
        rel_y = gaze_y - KB_ORIGIN_Y
        col = int(rel_x // (KEY_W + KEY_MARGIN))
        row = int(rel_y // (KEY_H + KEY_MARGIN))
        focused_key = None
        if 0 <= col < self.num_cols and 0 <= row < self.num_rows:
            kidx = int(row * self.num_cols + col)
            focused_key = kidx
        else:
            focused_key = None
        
        # Only change focus if it's been stable for a few frames
        if not hasattr(self, 'focus_stability_count'):
            self.focus_stability_count = 0
            self.pending_focus = None
            
        if self.pending_focus != focused_key:
            self.pending_focus = focused_key
            self.focus_stability_count = 0
        else:
            self.focus_stability_count += 1
            
        # Update actual focus after stability threshold
        if self.focus_stability_count >= 2:  # Require 2 frames of stability
            self.focused_key = focused_key
        
        # تحديث dwell counts
        for i in range(self.num_keys):
            if i == self.focused_key:
                self.dwell_counts[i] += 1
            else:
                self.dwell_counts[i] = 0

        # منطق الاختيار
        now = time.time()
        layout = EN_LAYOUT if self.active_lang == 'en' else AR_LAYOUT

        # blink selection with improved timing
        if ls.get('blink', False) and (now - self.last_selection_time) > SELECTION_DEBOUNCE:
            if self.focused_key is not None and self.dwell_counts[self.focused_key] >= DWELL_FRAMES_REQUIRED:
                r = self.focused_key // self.num_cols
                c = self.focused_key % self.num_cols
                label = layout[r][c]
                self.apply_label(label)
                self.dwell_counts[self.focused_key] = 0
                self.last_selection_time = now

        # long-dwell fallback with improved accuracy
        if (now - self.last_selection_time) > SELECTION_DEBOUNCE and self.focused_key is not None:
            if self.dwell_counts[self.focused_key] >= DWELL_FRAMES_REQUIRED * LONG_DWELL_MULT:
                r = self.focused_key // self.num_cols
                c = self.focused_key % self.num_cols
                label = layout[r][c]
                self.apply_label(label)
                self.dwell_counts[self.focused_key] = 0
                self.last_selection_time = now

        # اطلب إعادة رسم
        self.update()
        
    def handle_calibration(self, gaze_x, gaze_y, blink):
        """Handle calibration process"""
        # Check if calibration is complete
        if self.current_calibration_point >= len(self.calibration_points):
            self.finish_calibration()
            return
            
        # Get current calibration point
        point = self.calibration_points[self.current_calibration_point]
        target_x = int(point[0] * WINDOW_W)
        target_y = int(point[1] * WINDOW_H)
        
        # Calculate distance to target
        distance = ((gaze_x - target_x) ** 2 + (gaze_y - target_y) ** 2) ** 0.5
        
        # If gaze is close to target, increment dwell count
        if distance < 50:  # 50 pixels threshold
            self.calibration_dwell_count += 1
            
            # If dwell count reaches threshold, record calibration data and move to next point
            if self.calibration_dwell_count >= 30:  # 30 frames (1 second at 30 FPS)
                # Record calibration data
                self.calibration_data.append({
                    'target': (point[0], point[1]),
                    'gaze': (gaze_x / WINDOW_W, gaze_y / WINDOW_H)
                })
                
                # Move to next point
                self.current_calibration_point += 1
                self.calibration_dwell_count = 0
        else:
            # Reset dwell count if gaze moves away
            self.calibration_dwell_count = 0
            
        # Allow skipping with blink
        if blink and (time.time() - self.last_selection_time) > SELECTION_DEBOUNCE:
            # Record current data and move to next point
            self.calibration_data.append({
                'target': (point[0], point[1]),
                'gaze': (gaze_x / WINDOW_W, gaze_y / WINDOW_H)
            })
            
            # Move to next point
            self.current_calibration_point += 1
            self.calibration_dwell_count = 0
            self.last_selection_time = time.time()
            
        # Update UI
        self.update()
        
    def start_calibration(self):
        """Start the calibration process"""
        # Show confirmation dialog
        reply = QtWidgets.QMessageBox.question(
            self, 'Start Calibration',
            'Starting calibration will improve eye tracking accuracy.\n\n'
            'Please follow these steps:\n'
            '1. Look at each red dot until it turns green\n'
            '2. Try to keep your head still during calibration\n'
            '3. You can blink to skip a point if needed\n\n'
            'Start calibration now?',
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.Yes
        )
        
        if reply == QtWidgets.QMessageBox.Yes:
            # Reset calibration state
            self.calibration_mode = True
            self.current_calibration_point = 0
            self.calibration_dwell_count = 0
            self.calibration_data = []
            self.calibration_complete = False
            self.update()
            
    def finish_calibration(self):
        """Finish calibration and compute calibration model"""
        # Exit calibration mode
        self.calibration_mode = False
        self.calibration_complete = True
        
        # Compute calibration model (simple linear regression)
        # This is a placeholder for a more sophisticated calibration model
        if len(self.calibration_data) >= 5:  # Need at least 5 points for a decent calibration
            # Extract data points
            targets_x = [d['target'][0] for d in self.calibration_data]
            targets_y = [d['target'][1] for d in self.calibration_data]
            gaze_x = [d['gaze'][0] for d in self.calibration_data]
            gaze_y = [d['gaze'][1] for d in self.calibration_data]
            
            # Calculate calibration quality (average error distance)
            error_distances = []
            for i in range(len(targets_x)):
                target_x, target_y = targets_x[i], targets_y[i]
                gaze_point_x, gaze_point_y = gaze_x[i], gaze_y[i]
                
                # Calculate Euclidean distance
                distance = ((target_x - gaze_point_x)**2 + (target_y - gaze_point_y)**2)**0.5
                error_distances.append(distance)
            
            # Average error (lower is better)
            avg_error = sum(error_distances) / len(error_distances)
            quality_score = max(0, min(100, 100 - (avg_error * 100)))
            
            # Store calibration data for future use
            self.calibration_model = {
                'targets_x': targets_x,
                'targets_y': targets_y,
                'gaze_x': gaze_x,
                'gaze_y': gaze_y,
                'quality_score': quality_score,
                'avg_error': avg_error
            }
            
            # Save calibration data to file
            self.save_calibration()
            
            # Show success message with quality information
            QtWidgets.QMessageBox.information(self, "Calibration Complete", 
                                          f"Calibration completed successfully!\n\n"
                                          f"Quality Score: {quality_score:.1f}%\n"
                                          f"Average Error: {avg_error:.4f}")
        else:
            # Show error message
            QtWidgets.QMessageBox.warning(self, "Calibration Failed", 
                                       "Not enough calibration points collected. Please try again.")
            
        # Reset calibration state
        self.current_calibration_point = 0
        self.calibration_dwell_count = 0
        
    def save_calibration(self):
        """Save calibration data to file"""
        if not hasattr(self, 'calibration_model'):
            return
            
        try:
            import json
            with open(CALIBRATION_FILE, 'w') as f:
                json.dump(self.calibration_model, f)
        except Exception as e:
            print(f"Error saving calibration data: {e}")
            
    def load_calibration(self):
        """Load calibration data from file"""
        try:
            import json
            if os.path.exists(CALIBRATION_FILE):
                with open(CALIBRATION_FILE, 'r') as f:
                    self.calibration_model = json.load(f)
                self.calibration_complete = True
                return True
        except Exception as e:
            print(f"Error loading calibration data: {e}")
        return False
        
    def reset_calibration(self):
        """Reset calibration data and remove saved file"""
        if hasattr(self, 'calibration_model'):
            delattr(self, 'calibration_model')
        self.calibration_complete = False
        
        # Remove calibration file if it exists
        if os.path.exists(CALIBRATION_FILE):
            try:
                os.remove(CALIBRATION_FILE)
                return True
            except Exception as e:
                print(f"Error removing calibration file: {e}")
                return False
        return True
        
    def reset_calibration_with_confirmation(self):
        """Reset calibration with user confirmation"""
        reply = QtWidgets.QMessageBox.question(
            self, 'Reset Calibration',
            'Are you sure you want to reset calibration data?\n'
            'This will delete your saved calibration settings.',
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No
        )
        
        if reply == QtWidgets.QMessageBox.Yes:
            success = self.reset_calibration()
            if success:
                QtWidgets.QMessageBox.information(self, "Reset Complete", 
                                          "Calibration data has been reset successfully.")
            else:
                QtWidgets.QMessageBox.warning(self, "Reset Failed", 
                                       "Failed to reset calibration data. Please try again.")
        
    def apply_calibration(self, raw_x, raw_y):
        """Apply calibration model to raw gaze coordinates"""
        if not hasattr(self, 'calibration_model'):
            return raw_x, raw_y
            
        model = self.calibration_model
        
        # Simple linear mapping from raw gaze to calibrated screen coordinates
        # This is a basic implementation that could be improved with more sophisticated models
        
        # Calculate average offsets
        x_offsets = [t - g for t, g in zip(model['targets_x'], model['gaze_x'])]
        y_offsets = [t - g for t, g in zip(model['targets_y'], model['gaze_y'])]
        
        avg_x_offset = sum(x_offsets) / len(x_offsets) if x_offsets else 0
        avg_y_offset = sum(y_offsets) / len(y_offsets) if y_offsets else 0
        
        # Apply offset correction
        calibrated_x = np.clip(raw_x + avg_x_offset, 0.0, 1.0)
        calibrated_y = np.clip(raw_y + avg_y_offset, 0.0, 1.0)
        
        return calibrated_x, calibrated_y

    # -------------------------
    # التقاط يدوي لنقطة المعايرة عبر SPACE (غير مستخدم لكن نجعله لالتقاط المسافة)
    # -------------------------
    def keyPressEvent(self, ev):
        # السماح بمفتاح المسافة لإدخال فعلي عندما يريد المستخدم
        if ev.key() == QtCore.Qt.Key_Space:
            # فقط إذا لم نكن في وضع calibration (أزلناه)
            self.apply_label('SPACE')
        else:
            super().keyPressEvent(ev)

# -------------------------
# نقطة الدخول
# -------------------------
def main_app():
    app = QtWidgets.QApplication(sys.argv)
    
    # Create splash screen to show during initialization
    splash_pixmap = QtGui.QPixmap(400, 200)
    splash_pixmap.fill(QtCore.Qt.white)
    splash = QtWidgets.QSplashScreen(splash_pixmap)
    
    # Add version and loading text to splash screen
    painter = QtGui.QPainter(splash_pixmap)
    painter.setPen(QtCore.Qt.black)
    painter.setFont(QtGui.QFont('Arial', 12))
    painter.drawText(splash_pixmap.rect(), QtCore.Qt.AlignCenter, "Eye Tracking Keyboard\nVersion 2.0\n\nInitializing camera and models...")
    painter.end()
    splash.setPixmap(splash_pixmap)
    splash.show()
    app.processEvents()
    
    # Initialize the keyboard widget
    widget = KeyboardWidget()
    
    # Wait for camera initialization (max 3 seconds)
    camera_init_timeout = 3.0  # seconds
    start_time = time.time()
    camera_ready = False
    
    while time.time() - start_time < camera_init_timeout:
        with state_lock:
            if 'ts' in landmark_state and time.time() - landmark_state['ts'] < 1.0:
                camera_ready = True
                break
        time.sleep(0.1)
        app.processEvents()  # Keep UI responsive
    
    # Show the main widget and close splash
    widget.show()
    splash.finish(widget)
    
    # Add a message about camera status
    if not camera_ready:
        QtWidgets.QMessageBox.warning(widget, "Camera Warning", 
                          "Camera initialization may not be complete. \n"
                          "Please ensure your camera is connected and permissions are granted.")
    
    ret = app.exec_()
    # اطلب إيقاف خيط الكاميرا
    stop_event.set()
    return ret

if __name__ == "__main__":
    sys.exit(main_app())
