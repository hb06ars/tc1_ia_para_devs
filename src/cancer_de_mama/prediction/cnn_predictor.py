import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


class BreastCancerCNNPredictor:
    """Loads the BreaKHis MobileNetV2 model and classifies one histology image."""

    SUPPORTED_FORMATS = {"JPEG", "PNG", "BMP"}
    MODEL_ARCHITECTURE = "mobilenetv2_breakhis"

    def __init__(self, model_path, metadata_path):
        model_path = Path(model_path)
        metadata_path = Path(metadata_path)
        if not metadata_path.is_file():
            raise FileNotFoundError(
                "Modelo CNN não encontrado. Execute todas as células do notebook "
                "data/cnn_cancer_de_mama/cnn_cancer_de_mama.ipynb."
            )

        with metadata_path.open(encoding="utf-8") as file:
            metadata = json.load(file)
        model_file = metadata.get("model_file", model_path.name)
        if not isinstance(model_file, str) or Path(model_file).name != model_file:
            raise ValueError("O arquivo de modelo indicado nos metadados é inválido.")
        model_path = metadata_path.parent / model_file
        if not model_path.is_file():
            raise FileNotFoundError(f"Modelo CNN não encontrado: {model_path}")

        self.threshold = float(metadata["decision_threshold"])
        self.image_size = int(metadata["image_size"])
        self.threshold_unit = metadata.get("threshold_unit")
        self.model_architecture = metadata.get("model_architecture")
        if (
            not 0 <= self.threshold <= 1
            or self.image_size <= 0
            or self.threshold_unit != "image"
            or self.model_architecture != self.MODEL_ARCHITECTURE
        ):
            raise ValueError("Os metadados do modelo CNN BreaKHis são inválidos.")

        try:
            import tensorflow as tf
        except ModuleNotFoundError as error:
            if error.name == "tensorflow":
                raise ModuleNotFoundError(
                    "TensorFlow ausente. Instale as dependências de "
                    "data/cnn_cancer_de_mama/cnn_requirements.txt."
                ) from error
            raise

        self._tf = tf
        self.model = tf.keras.models.load_model(model_path, compile=False)

    def predict(self, image_bytes):
        try:
            with Image.open(BytesIO(image_bytes)) as source:
                if source.format not in self.SUPPORTED_FORMATS:
                    raise ValueError("Envie uma imagem JPEG, PNG ou BMP válida.")
                if source.width * source.height > 50_000_000:
                    raise ValueError("A imagem excede o limite de resolução permitido.")
                image = source.convert("RGB").resize(
                    (self.image_size, self.image_size), Image.Resampling.BILINEAR
                )
                image_array = np.asarray(image, dtype=np.float32)
        except Image.DecompressionBombError as error:
            raise ValueError("A imagem excede o limite de resolução permitido.") from error

        image_array = self._tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )
        batch = np.expand_dims(image_array, axis=0)
        model_output = self.model(batch, training=False)
        score_malignant = float(np.asarray(model_output).reshape(-1)[0])

        return {
            "diagnosis": (
                "Maligno" if score_malignant >= self.threshold else "Benigno"
            ),
            "score_malignant": score_malignant,
            "threshold": self.threshold,
        }
