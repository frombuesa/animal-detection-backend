from fastapi import FastAPI, File, UploadFile, Response
from ultralytics import YOLO
from PIL import Image
import io
import numpy as np
from huggingface_hub import hf_hub_download 

app = FastAPI()

# Download the pre-trained model
model_path = hf_hub_download(
    repo_id="frombuesa/yolov11s-animal-detection",
    filename="best.pt"
)
print(f"Model downloaded successfully to: {model_path}")

# Load the YOLOv11 model
model = YOLO(model_path)
print("Model loaded successfully!")

# Health check endpoint
@app.get("/")
def home():
    return {"message": "Animal Detection API is running!"}

# Performs object detection and returns structural data (JSON).
@app.post("/detection")
async def predict_json(file: UploadFile = File(...)):
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data))

    # Perform inference
    results = model(image)
    result = results[0]

    # Format the detection results into a structured JSON response
    detections = []
    for box in result.boxes:
        detections.append({
            "class": result.names[int(box.cls)],
            "confidence": round(float(box.conf), 2),
            "box": [round(float(b), 2) for b in box.xyxy[0]]
        })

    return {"filename": file.filename, "detections": detections}

# Performs object detection and returns the processed image with drawn bounding boxes.
@app.post("/detection/visualization")
async def predict_image(file: UploadFile = File(...)):
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data))

    results = model(image)
    result = results[0]

    # Generate the annotated image using YOLO's built-in plotter.
    # Returns a NumPy array in BGR format (OpenCV standard).
    plotted_image_numpy = result.plot()

    # Convert the NumPy array from BGR to RGB for correct color display in browsers.
    plotted_image = Image.fromarray(plotted_image_numpy[..., ::-1])

    # Save the processed image to an in-memory byte buffer.
    img_byte_arr = io.BytesIO()
    plotted_image.save(img_byte_arr, format='JPEG')
    
   # Return the image binary directly as a streaming response
    return Response(content=img_byte_arr.getvalue(), media_type="image/jpeg")