
import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError
from contextlib import asynccontextmanager
import io


# 1. Define CNN model

class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# 2. FashionMNIST class labels

labels = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]


# 3. Load model once at startup

@asynccontextmanager
async def lifespan(app: FastAPI):

    model = CNN()

    model.load_state_dict(
        torch.load(
            "checkpoints/best_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()
    app.state.model = model

    yield


app = FastAPI(lifespan=lifespan)


# 4. POST prediction endpoint

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Check uploaded file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="File must be an image"
        )

    try:
        # Read and process image
        image_data = await file.read()

        image = Image.open(io.BytesIO(image_data)).convert("L")
        image = image.resize((28, 28))

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    # Convert image into tensor
    image_tensor = torch.tensor(
        list(image.getdata()),
        dtype=torch.float32
    ).reshape(1, 1, 28, 28) / 255.0

    # Apply same normalization used during training
    image_tensor = (image_tensor - 0.5) / 0.5

    # Predict image
    with torch.inference_mode():

        output = app.state.model(image_tensor)

        probabilities = torch.softmax(output, dim=1)

        confidence, predicted = torch.max(probabilities, dim=1)

    # Return prediction
    return {
        "label": labels[predicted.item()],
        "confidence": round(confidence.item(), 4)
    }
