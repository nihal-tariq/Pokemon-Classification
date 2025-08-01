import os
import io

import torch
import timm
from PIL import Image
from torchvision import transforms
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from app.utils.class_names import get_class_names


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


DATASET_DIR = os.path.join(BASE_DIR, "data", "train")
MODEL_PATH = os.path.join(BASE_DIR, "model",
                          "efficientnet_b3_pokemon.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class_names = get_class_names(DATASET_DIR)


# Load the model
model = timm.create_model("efficientnet_b3",
                          pretrained=False,
                          num_classes=len(class_names))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
model.to(device)


# Define preprocessing pipeline
transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


app = FastAPI()


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """
    Accepts an image file and returns the predicted class using
    a pretrained EfficientNet-B3 model.
    """
    try:
        # Read the uploaded image as bytes and convert to RGB format
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # Apply preprocessing transformations
        image_tensor = transform(image).unsqueeze(0).to(device)

        # Make prediction
        with torch.no_grad():
            outputs = model(image_tensor)
            _, predicted_idx = outputs.max(1)
            predicted_class = class_names[predicted_idx.item()]

        return JSONResponse(content={"predicted_class": predicted_class})

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
