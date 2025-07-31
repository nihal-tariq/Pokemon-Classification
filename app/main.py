import os

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import torch
from torchvision import transforms
from PIL import Image
import timm
import io


from app.utils.class_names import get_class_names


# Get the absolute path to the current script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset and model paths relative to current file
DATASET_DIR = os.path.join(BASE_DIR, "data", "train")
MODEL_PATH = os.path.join(BASE_DIR, "model", "efficientnet_b3_pokemon.pth")


# ✅ Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Load class labels (you must have this list)
class_names = get_class_names(DATASET_DIR)

# ✅ Load the model
model = timm.create_model("efficientnet_b3", pretrained=False, num_classes=len(class_names))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
model.to(device)

# ✅ Define preprocessing pipeline
transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],  # ImageNet mean
                         [0.229, 0.224, 0.225])  # ImageNet std
])

app = FastAPI()


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # Preprocess
        image_tensor = transform(image).unsqueeze(0).to(device)

        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            _, predicted_idx = outputs.max(1)
            predicted_class = class_names[predicted_idx.item()]

        return JSONResponse(content={"predicted_class": predicted_class})

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
