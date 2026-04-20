import cv2

# Start webcam
cap = cv2.VideoCapture(0)

# Background subtractor (detects moving objects)
fgbg = cv2.createBackgroundSubtractorMOG2()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Apply background subtraction
    fgmask = fgbg.apply(frame)

    # Find contours (moving objects)
    contours, _ = cv2.findContours(fgmask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Ignore small objects (noise)
        if area > 500:
            x, y, w, h = cv2.boundingRect(cnt)

            # Draw rectangle around moving object
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            # Label as vehicle
            cv2.putText(frame, "Vehicle", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            # 🔥 Violation text (added here)
            cv2.putText(frame, "Violation Detected", (x, y+h+20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)

    # Show output
    cv2.imshow("Traffic Monitoring", frame)
    cv2.imshow("Detection Mask", fgmask)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()