import io
import base64
import math
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import transforms, models
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
import pydicom


class ChestXRayPipeline:
    def __init__(self, model_path: str, device: str = "cpu", mc_dropout_samples: int = 10):
        self.device = torch.device(device)
        self.classes = ['NORMAL', 'PNEUMONIA']
        self.mc_dropout_samples = mc_dropout_samples

        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(512, 2)
        )

        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        self.target_layers = [self.model.layer4[-1]]
        self.cam = GradCAM(model=self.model, target_layers=self.target_layers)

    def preprocess_image(self, image_bytes: bytes, is_dicom: bool = False) -> torch.Tensor:
        if is_dicom:
            dicom_data = pydicom.dcmread(io.BytesIO(image_bytes))
            pixel_array = dicom_data.pixel_array

            if pixel_array.dtype != np.uint8:
                pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min()) * 255
                pixel_array = pixel_array.astype(np.uint8)

            if len(pixel_array.shape) == 2:
                pixel_array = np.stack([pixel_array] * 3, axis=-1)

            image = Image.fromarray(pixel_array)
        else:
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')

        return self.transform(image).unsqueeze(0).to(self.device)

    def _detect_file_format(self, image_bytes: bytes) -> str:
        """determines file format based on magic bytes"""
        # DICOM: starts with 'DICM' on position 128
        if len(image_bytes) > 132 and image_bytes[128:132] == b'DICM':
            return 'dicom'
        # JPEG: starts with FF D8 FF
        elif image_bytes[:3] == b'\xff\xd8\xff':
            return 'jpeg'
        # PNG: starts with 89 50 4E 47
        elif image_bytes[:4] == b'\x89PNG':
            return 'png'
        else:
            return 'image'

    def predict(self, image_bytes: bytes, use_mc_dropout: bool = False, mc_dropout_samples: int = None) -> dict:
        file_format = self._detect_file_format(image_bytes)
        is_dicom = (file_format == 'dicom')

        tensor = self.preprocess_image(image_bytes, is_dicom=is_dicom)

        if mc_dropout_samples is None:
            mc_dropout_samples = self.mc_dropout_samples

        if use_mc_dropout and mc_dropout_samples > 0:
            self.model.train()
            predictions = []

            with torch.no_grad():
                for _ in range(mc_dropout_samples):
                    outputs = self.model(tensor)
                    probs = torch.softmax(outputs, dim=1)[0]
                    predictions.append(probs)

            mean_probs = torch.mean(torch.stack(predictions), dim=0)
            std_probs = torch.std(torch.stack(predictions), dim=0)

            pred_idx = torch.argmax(mean_probs).item()
            confidence = float(mean_probs[pred_idx].item())

            uncertainty_val = float(std_probs[pred_idx].item())
            if math.isnan(uncertainty_val) or math.isinf(uncertainty_val):
                uncertainty = 0.0
            else:
                uncertainty = round(uncertainty_val, 4)

            self.model.eval()
        else:
            with torch.no_grad():
                outputs = self.model(tensor)
                mean_probs = torch.softmax(outputs, dim=1)[0]
                pred_idx = torch.argmax(mean_probs).item()
                confidence = mean_probs[pred_idx].item()
                uncertainty = 0.0

        targets = [ClassifierOutputTarget(pred_idx)]
        grayscale_cam = self.cam(input_tensor=tensor, targets=targets)[0]

        if is_dicom:
            dicom_data = pydicom.dcmread(io.BytesIO(image_bytes))
            pixel_array = dicom_data.pixel_array
            if pixel_array.dtype != np.uint8:
                pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min()) * 255
                pixel_array = pixel_array.astype(np.uint8)
            if len(pixel_array.shape) == 2:
                pixel_array = np.stack([pixel_array] * 3, axis=-1)
            original_image = Image.fromarray(pixel_array).resize((224, 224))
        else:
            original_image = Image.open(io.BytesIO(image_bytes)).convert('RGB').resize((224, 224))

        original_image_np = np.float32(original_image) / 255.0
        visualization = show_cam_on_image(original_image_np, grayscale_cam, use_rgb=True)

        heatmap_image = Image.fromarray((visualization * 255).astype(np.uint8))
        heatmap_buffer = io.BytesIO()
        heatmap_image.save(heatmap_buffer, format='PNG')
        heatmap_base64 = base64.b64encode(heatmap_buffer.getvalue()).decode('utf-8')

        original_buffer = io.BytesIO()
        original_image.save(original_buffer, format='PNG')
        original_base64 = base64.b64encode(original_buffer.getvalue()).decode('utf-8')

        result = {
            "prediction": self.classes[pred_idx],
            "confidence": round(confidence, 4),
            "uncertainty": round(uncertainty, 4) if use_mc_dropout else None,
            "probabilities": {
                "NORMAL": round(mean_probs[0].item(), 4),
                "PNEUMONIA": round(mean_probs[1].item(), 4)
            },
            "heatmap_base64": heatmap_base64,
            "original_image_base64": original_base64
        }

        if use_mc_dropout and uncertainty > 0.1:
            result["warning"] = "⚠️ ВЫСОКАЯ НЕОПРЕДЕЛЕННОСТЬ: Требуется осмотр врача"

        return result