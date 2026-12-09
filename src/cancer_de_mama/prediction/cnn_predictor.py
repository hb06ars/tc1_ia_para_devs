import json
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


class BreastCancerCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.35), nn.Linear(192, 1))

    def forward(self, inputs):
        return self.classifier(self.features(inputs)).squeeze(1)


class BreastCancerResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)

    def forward(self, inputs):
        return self.backbone(inputs).squeeze(1)


class BreastCancerDenseNet121(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.densenet121(weights=None)
        self.backbone.classifier = nn.Linear(self.backbone.classifier.in_features, 1)

    def forward(self, inputs):
        return self.backbone(inputs).squeeze(1)


class BreastCancerCNNPredictor:
    """Loads CNN weights and classifies one cropped mammogram image."""

    SUPPORTED_FORMATS = {"JPEG", "PNG", "BMP"}

    def __init__(self, model_path, metadata_path):
        model_path = Path(model_path)
        metadata_path = Path(metadata_path)
        if not metadata_path.is_file():
            raise FileNotFoundError(
                "Modelo CNN não encontrado. Execute todas as células do notebook "
                "data/cnn_cancer_de_mama/cnn_cancer_mama.ipynb."
            )

        with metadata_path.open(encoding="utf-8") as file:
            metadata = json.load(file)
        model_file = metadata.get("model_file", model_path.name)
        if not isinstance(model_file, str) or Path(model_file).name != model_file:
            raise ValueError("O arquivo de pesos indicado nos metadados é inválido.")
        model_path = metadata_path.parent / model_file
        if not model_path.is_file():
            raise FileNotFoundError(f"Pesos do modelo CNN não encontrados: {model_path}")

        self.threshold = float(metadata["decision_threshold"])
        self.image_size = int(metadata["image_size"])
        if not 0 <= self.threshold <= 1 or self.image_size <= 0:
            raise ValueError("Os metadados do modelo CNN são inválidos.")
        self.threshold_unit = metadata.get("threshold_unit", "lesion")
        if self.threshold_unit != "lesion":
            raise ValueError("O limiar salvo não corresponde à classificação de uma imagem por vez.")

        self.model_architecture = metadata.get("model_architecture", "cnn_from_scratch")
        if self.model_architecture in {"resnet18_transfer", "densenet121_transfer"}:
            mean = metadata.get("normalization_mean", [0.485, 0.456, 0.406])
            std = metadata.get("normalization_std", [0.229, 0.224, 0.225])
            if (
                len(mean) != 3
                or len(std) != 3
                or any(float(value) <= 0 for value in std)
            ):
                raise ValueError("Normalização do modelo pré-treinado inválida nos metadados.")
            self.image_transform = transforms.Compose(
                [
                    transforms.Resize(
                        (self.image_size, self.image_size),
                        interpolation=transforms.InterpolationMode.BILINEAR,
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=tuple(float(value) for value in mean),
                        std=tuple(float(value) for value in std),
                    ),
                ]
            )
            if self.model_architecture == "resnet18_transfer":
                self.model = BreastCancerResNet18()
            else:
                self.model = BreastCancerDenseNet121()
        elif self.model_architecture == "cnn_from_scratch":
            self.image_transform = None
            self.model = BreastCancerCNN()
        else:
            raise ValueError(
                f"Arquitetura CNN não suportada: {self.model_architecture}"
            )
        self.model.load_state_dict(
            torch.load(model_path, map_location="cpu", weights_only=True)
        )
        self.model.eval()

    def predict(self, image_bytes):
        try:
            with Image.open(BytesIO(image_bytes)) as source:
                if source.format not in self.SUPPORTED_FORMATS:
                    raise ValueError("Envie uma imagem JPEG, PNG ou BMP válida.")
                if source.width * source.height > 50_000_000:
                    raise ValueError("A imagem excede o limite de resolução permitido.")
                if self.model_architecture in {"resnet18_transfer", "densenet121_transfer"}:
                    image = source.convert("L").convert("RGB")
                    image_tensor = self.image_transform(image)
                else:
                    image = source.convert("L").resize(
                        (self.image_size, self.image_size), Image.Resampling.BILINEAR
                    )
                    image_array = np.asarray(image, dtype=np.float32).copy() / 255.0
                    image_tensor = torch.from_numpy(image_array).unsqueeze(0)
        except Image.DecompressionBombError as error:
            raise ValueError("A imagem excede o limite de resolução permitido.") from error

        image_tensor = image_tensor.unsqueeze(0)
        with torch.inference_mode():
            score_malignant = float(
                torch.sigmoid(self.model(image_tensor)).item()
            )

        return {
            "diagnosis": (
                "Maligno" if score_malignant >= self.threshold else "Benigno"
            ),
            "score_malignant": score_malignant,
            "threshold": self.threshold,
        }
