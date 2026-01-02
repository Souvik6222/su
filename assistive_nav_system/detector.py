
from ultralytics import YOLO
import cv2
import numpy as np

class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt"):
        print("Loading YOLOv8 model...")
        self.model = YOLO(model_path)
        print("Model loaded.")
        
        # COCO Class mapping focused on navigation relevant objects
        self.class_names = self.model.names
        
    def get_category_label(self, cls_id, default_label):
        """
        Maps standard COCO classes to user-friendly navigation categories.
        """
        # 0: Person
        if cls_id == 0:
            return "Person"
        
        # Vehicles
        if cls_id in [1, 2, 3, 5, 7]: 
            return "Vehicle"
            
        # Furniture / Static Obstacles
        if cls_id in [56, 57, 59, 60]: # Chair, Couch, Bed, Dining Table
            return "Obstacle" # or "Chair" specifically
            
        # Return default label for others or generic "Obstacle"
        # We can treat large unknown objects as obstacles
        return default_label

    def detect(self, frame):
        """
        Run inference and return structured data.
        """
        # Run YOLOv8 inference
        # conf=0.5 to reduce false positives
        results = self.model.predict(frame, conf=0.5, verbose=False, device='cpu')
        
        detections = []
        h, w, _ = frame.shape
        frame_area = h * w
        
        result = results[0]
        
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            
            raw_label = self.class_names.get(cls_id, "Unknown")
            label = self.get_category_label(cls_id, raw_label)
            
            # --- Depth/Distance Estimation (Heuristic based on bbox area) ---
            box_area = (x2 - x1) * (y2 - y1)
            coverage = box_area / frame_area
            
            distance = "Far"
            if coverage > 0.25:
                distance = "Very Close"
            elif coverage > 0.05:
                distance = "Near"
            
            # --- Direction Estimation ---
            cx = (x1 + x2) / 2
            
            direction = "Center"
            if cx < w / 3:
                direction = "Left"
            elif cx > 2 * w / 3:
                direction = "Right"
            
            # Filter: Only report relevant navigation items
            # We skip small "Far" objects to reduce noise, unless they are people/vehicles
            if distance == "Far" and label not in ["Person", "Vehicle"]:
                continue
                
            detections.append({
                "label": label,
                "confidence": conf,
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "distance": distance,
                "direction": direction,
                "original_label": raw_label
            })
            
        return detections
