# Face Detection using Haar Cascades with OpenCV and Matplotlib

## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`  
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`  
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files 
### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image  
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces  
- Step 3: Draw white rectangles around detected faces with thickness 10  
- Step 4: Return the processed image with rectangles  

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image  
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes  
- Step 3: Draw white rectangles around detected eyes with thickness 10  
- Step 4: Return the processed image with rectangles  

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images  
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted  

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`  
- Step 2: Loop to continuously read frames from webcam  
- Step 3: Apply `detect_face()` function on each frame  
- Step 4: Display the video frame with rectangles around detected faces  
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed  
- Step 6: Release video capture and destroy all OpenCV windows

## Code and Output

```
import cv2
import matplotlib.pyplot as plt

# Read image
img = cv2.imread('images.jpg')

# Convert BGR to RGB
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Extract ROI
roi = img[100:300, 100:300]

# Display original and ROI
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(img)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(roi)
plt.title("Extracted ROI")
plt.axis('off')

plt.show()
```
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/bc109696-d0ac-4434-8697-81698ae27560" />

```
import cv2
import matplotlib.pyplot as plt

# Load image
img = cv2.imread('images.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Detect faces
faces = face_cascade.detectMultiScale(
    gray, scaleFactor=1.1, minNeighbors=5
)

# Draw rectangles
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)

# Display image
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img)
plt.title("Face Detection")
plt.axis('off')
plt.show()
```

<img width="463" height="522" alt="image" src="https://github.com/user-attachments/assets/bd35e4e5-e32e-4a2c-a53a-7744db7680f1" />

```

import cv2
import matplotlib.pyplot as plt

# Read image
img = cv2.imread('images1.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Load Haar Cascade classifiers
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml'
)

# Detect face (only for locating eyes)
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=6,
    minSize=(100, 100)
)

# Detect eyes inside face
for (x, y, w, h) in faces:

    face_gray = gray[y:y+h, x:x+w]

    # Upper portion of face
    upper_face = face_gray[0:int(h*0.55), :]

    eyes = eye_cascade.detectMultiScale(
        upper_face,
        scaleFactor=1.05,
        minNeighbors=5,
        minSize=(25, 15)
    )

    # Draw only eye rectangles
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(
            img,
            (x+ex, y+ey),
            (x+ex+ew, y+ey+eh),
            (0, 255, 0),
            2
        )

# Convert BGR to RGB
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Display output
plt.figure(figsize=(8, 8))
plt.imshow(img)
plt.title("Eye Detection")
plt.axis('off')
plt.show()


```
<img width="843" height="492" alt="image" src="https://github.com/user-attachments/assets/c4e44ba6-1902-4b85-9d70-c804b4991d00" />

```
import cv2
import matplotlib.pyplot as plt

# Load face cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Open webcam
cap = cv2.VideoCapture(0)

plt.ion()

try:
    fig, ax = plt.subplots()

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Camera not detected")
            break

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray, 1.1, 5
        )

        # Draw rectangles and labels
        for (x, y, w, h) in faces:
            cv2.rectangle(
                frame, (x,y), (x+w,y+h), (0,255,0), 2
            )

            cv2.putText(
                frame, "Face Detected",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0,255,0), 2
            )

        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Display using Matplotlib
        ax.clear()
        ax.imshow(frame)
        ax.set_title("Real-Time Face Detection")
        ax.axis('off')

        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.01)

except KeyboardInterrupt:
    print("Webcam stopped")

finally:
    cap.release()
    plt.ioff()
    plt.close()
```
<img width="1600" height="900" alt="WhatsApp Image 2026-11-27 at 12 56 45 PM" src="https://github.com/user-attachments/assets/c753c08c-cde2-42d0-a981-fb4a0bfb346f" />

## Result:


Thus, ROI extraction, face detection, eye detection, and real-time face detection using OpenCV were performed successfully.

