
import cv2
import time
import sys
from detector import ObjectDetector
from audio import VoiceAnnouncer

def main():
    print("--------------------------------------------------")
    print("      Assistive Navigation System for the Blind   ")
    print("--------------------------------------------------")
    print("Initializing components...")
    
    # 1. Initialize Voice Engine (Threaded)
    # Using a cooldown of 4 seconds to prevent constant repetition of the same object
    voice = VoiceAnnouncer(cooldown=4.0)
    voice.announce("Assistive system starting up.")
    
    # 2. Initialize Object Detector (YOLOv8)
    try:
        detector = ObjectDetector() # Downloads model on first run
    except Exception as e:
        print(f"Error loading model: {e}")
        voice.announce("Error loading AI model.")
        sys.exit(1)

    # 3. Initialize Camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        voice.announce("Camera not found.")
        sys.exit(1)
        
    print("System Ready. Press 'q' to exit.")
    voice.announce("System ready. Scanning.")
    
    # Helper to prioritize messages
    # very close > near > far
    dist_priority = {"Very Close": 3, "Near": 2, "Far": 1}

    try:
        while True:
            start_time = time.time()
            
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame. Retrying...")
                time.sleep(0.1)
                continue
            
            # Resize for faster processing if needed, though YOLO handles it
            # frame = cv2.resize(frame, (640, 480))
            
            # --- Detection Phase ---
            detections = detector.detect(frame)
            
            # --- Logic & Feedback Phase ---
            # Sort detections by urgency (Distance)
            sorted_detections = sorted(detections, 
                                     key=lambda x: dist_priority.get(x['distance'], 0), 
                                     reverse=True)
            
            # We want to convey the most critical info.
            # If multiple objects, we might process the top 2-3 most urgent.
            
            for i, det in enumerate(sorted_detections):
                label = det['label']
                dist = det['distance']
                direction = det['direction']
                
                # Visual Visualization
                x1, y1, x2, y2 = det['bbox']
                color = (0, 255, 0)
                if dist == "Very Close": color = (0, 0, 255)
                elif dist == "Near": color = (0, 255, 255)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} {dist}", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Audio Guidance Logic
                # Construct natural sounding phrases
                
                if dist == "Very Close":
                    msg = f"Stop! {label} very close {direction}"
                    # High priority, maybe bypass cooldown? 
                    # For now, just announce. 
                    voice.announce(msg)
                    
                elif dist == "Near":
                    msg = f"{label} near {direction}"
                    voice.announce(msg)
                    
                elif dist == "Far" and label == "Person":
                    # Only announce far objects if they are important (like People)
                    msg = f"Person ahead"
                    voice.announce(msg)
                
                # Limit to processing top 3 detections to avoid audio clutter
                if i >= 2: break

            # Performance stats
            fps = 1.0 / (time.time() - start_time)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow("Assistive Vision Feed", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Exiting...")
                voice.announce("Shutting down.")
                break
                
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        voice.stop()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
