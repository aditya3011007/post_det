import cv2
import time
from ultralytics import YOLO

def main():
    # --- CONFIGURATION ---
    model_path = 'best.pt'   # Ensure this file is in the same folder
    
    # Define which labels in your dataset are considered "Bad Posture"
    # The code will check if the detected class contains these words (case-insensitive)
    bad_posture_keywords = ['bad', 'slouch', 'hunched', 'incorrect'] 
    
    # Alert settings
    alert_cooldown = 2.0     # Seconds to wait between console alerts
    confidence_threshold = 0.5 # Only trust predictions with > 50% confidence
    # ---------------------

    print("Initializing Posture Check...")

    # 1. Load the Model
    try:
        model = YOLO(model_path)
        print(f"Model loaded successfully. Classes: {model.names}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("Make sure 'best.pt' is in the same folder as this script!")
        return

    # 2. Setup Webcam
    cap = cv2.VideoCapture(0) # 0 is usually the default laptop webcam
    if not cap.isOpened():
        print("❌ Error: Could not open webcam.")
        return

    # Set camera resolution (optional, helps with speed)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("✅ System Ready. Press 'q' to quit.")
    
    last_alert_time = 0

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to read from webcam.")
            break

        # 3. Run Inference
        # verbose=False keeps the terminal clean
        results = model(frame, verbose=False, conf=confidence_threshold)
        
        # 4. Analyze Results
        if results and results[0].probs:
            # Get the class with the highest probability
            top_class_index = results[0].probs.top1
            confidence = results[0].probs.top1conf.item()
            class_name = results[0].names[top_class_index]

            # Determine Status (Good vs Bad)
            is_bad_posture = any(keyword in class_name.lower() for keyword in bad_posture_keywords)

            # 5. Visual Feedback logic
            if is_bad_posture:
                color = (0, 0, 255) # Red (BGR format)
                status_text = f"WARNING: {class_name.upper()} ({confidence:.0%})"
                
                # Console Alert (throttled)
                current_time = time.time()
                if current_time - last_alert_time > alert_cooldown:
                    print(f"⚠️  Fix Posture! Detected: {class_name}")
                    last_alert_time = current_time
            else:
                color = (0, 255, 0) # Green
                status_text = f"Good: {class_name} ({confidence:.0%})"

            # Draw UI on the frame
            # Rectangle around the screen border
            h, w, _ = frame.shape
            cv2.rectangle(frame, (0, 0), (w, h), color, 20)
            
            # Text Background (for readability)
            (text_w, text_h), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
            cv2.rectangle(frame, (20, 20), (20 + text_w, 20 + text_h + 30), (0,0,0), -1)
            
            # Status Text
            cv2.putText(frame, status_text, (20, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)

        # 6. Show the Frame
        cv2.imshow('Posture Corrector (Press q to quit)', frame)

        # Exit on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Program ended.")

if __name__ == "__main__":
    main()