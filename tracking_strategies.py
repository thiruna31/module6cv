import cv2
import numpy as np
from abc import ABC, abstractmethod
import os


class TrackerStrategy(ABC):
    """
    Abstract Base Class for all tracking strategies.
    Defines the contract for frame processing.
    """
    @abstractmethod
    def update(self, frame, frame_count):
        """Process the frame and return the annotated frame."""
        pass


class ArucoStrategy(TrackerStrategy):
    """
    Marker-based tracking using ArUco codes with custom neon-green visualization.
    """
    def __init__(self):
        
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.params = cv2.aruco.DetectorParameters()
        print("Strategy ArucoStrategy Initialized.")

    def update(self, frame, frame_count):
        if frame is None: return frame
        
        
        detector = cv2.aruco.ArucoDetector(self.dictionary, self.params)
        corners, ids, _ = detector.detectMarkers(frame)
        
        if ids is not None:
            for corner_set in corners:
                pts = corner_set[0].astype(np.int32)
               
                cv2.polylines(frame, [pts], True, (57, 255, 20), 3)
                
               
                c_x = int(np.mean(pts[:, 0]))
                c_y = int(np.mean(pts[:, 1]))
                cv2.circle(frame, (c_x, c_y), 5, (0, 0, 255), -1)
                
        return frame


class CSRTStrategy(TrackerStrategy):
    """
    Markerless object tracking using the CSRT algorithm. 
    Auto-initializes on the center of the frame after a delay.
    """
    def __init__(self):
        self.tracker = None
        self.initialized = False
       
        self.bbox_color = (0, 255, 0) 
        print("Strategy CSRTStrategy Initialized.")

    def init_tracker(self, frame):
        h, w = frame.shape[:2]
        roi_size = 100
       
        start_box = (w//2 - roi_size//2, h//2 - roi_size//2, roi_size, roi_size)
        
        self.tracker = cv2.TrackerCSRT_create()
        self.tracker.init(frame, start_box)
        self.initialized = True
        print("CSRT Tracker Initialized at center.")

    def update(self, frame, frame_count):
        if frame is None: return frame
        
        if not self.initialized:
           
            h, w = frame.shape[:2]
            s = 100
            p1 = (w//2 - s//2, h//2 - s//2)
            p2 = (w//2 + s//2, h//2 + s//2)
            cv2.rectangle(frame, p1, p2, (200, 200, 200), 2)
            cv2.putText(frame, "Place object here & Wait", (p1[0]-20, p1[1]-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            
           
            if frame_count > 30:
                self.init_tracker(frame)
            return frame

        success, box = self.tracker.update(frame)
        if success:
            x, y, w, h = [int(v) for v in box]
            
            cv2.rectangle(frame, (x, y), (x + w, y + h), self.bbox_color, 3)
            cv2.putText(frame, "Target Locked", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.bbox_color, 2)
        else:
            cv2.putText(frame, "Tracking Lost", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            
        return frame


class SAM2Strategy(TrackerStrategy):
    """
    Mock/Demo Strategy for SAM-2, playing back pre-segmented data from files.
    NOTE: Requires 'static/segmentation.npz' and 'static/sam2_demo_video.mp4'.
    """
    def __init__(self):
        self.masks = []
        self.video_cap = None
        print("Strategy SAM2Strategy Initialized.")
        
        
        base_dir = os.path.dirname(os.path.abspath(__file__))
        
      
        self.video_path = os.path.join(base_dir, 'static', 'sam2_demo_video.mp4')
        self.mask_path = os.path.join(base_dir, 'static', 'segmentation.npz')
        
        print(f"DEBUG: SAM2 looking for video at: {self.video_path}")
        self.load_data()

    def load_data(self):
        if os.path.exists(self.mask_path):
            try:
                data = np.load(self.mask_path)
                if 'masks' in data:
                    self.masks = data['masks']
                print(f"Loaded {len(self.masks)} SAM2 masks.")
            except Exception as e:
                print(f"Error loading NPZ: {e}")
        else:
            print(f"ERROR: NPZ file not found at {self.mask_path}")
        
        if os.path.exists(self.video_path):
            self.video_cap = cv2.VideoCapture(self.video_path)
        else:
            print(f"ERROR: Video file not found at {self.video_path}")

    def update(self, frame, frame_count):
        
        
        if self.video_cap is None or not self.video_cap.isOpened():
             
            if os.path.exists(self.video_path):
                self.video_cap = cv2.VideoCapture(self.video_path)
            
            if self.video_cap is None or not self.video_cap.isOpened():
                
                if frame is not None:
                    cv2.putText(frame, "Video File Error - Check Terminal", (50,50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                    return frame
                return None

        ret, video_frame = self.video_cap.read()
        
        
        if not ret:
            self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, video_frame = self.video_cap.read()
            
        if not ret:
            return frame

        
        if len(self.masks) > 0:
            idx = int(self.video_cap.get(cv2.CAP_PROP_POS_FRAMES)) % len(self.masks)
            
            
            if idx < len(self.masks):
                current_mask = self.masks[idx].astype(np.uint8)
                if current_mask.shape[:2] != video_frame.shape[:2]:
                    current_mask = cv2.resize(current_mask, (video_frame.shape[1], video_frame.shape[0]))

                
                contours, _ = cv2.findContours(current_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(video_frame, contours, -1, (255, 255, 0), 3)
            
            cv2.putText(video_frame, "Mode: SAM2 (Offline Playback)", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            return video_frame
            
        return video_frame