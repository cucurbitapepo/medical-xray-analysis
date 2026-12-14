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


# Импорты для ROI кроппинга (закомментированы, так как кроппинг отключён)
# from scipy import ndimage
# from skimage import filters, morphology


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

    # ==========================================
    # ROI CROPPING MODULE (DISABLED BY DEFAULT)
    # ==========================================
    # Чтобы включить кроппинг:
    # 1. Раскомментируйте импорты ndimage, filters, morphology выше
    # 2. Раскомментируйте вызов self.crop_to_lungs() в preprocess_image()

    # def crop_to_lungs(self, image_array: np.ndarray) -> np.ndarray:
    #     """
    #     Эвристическая сегментация лёгких на рентгене.
    #     Использует порог Оцу + морфологические операции для выделения
    #     самых тёмных областей (воздух в лёгких).
    #     """
    #     try:
    #         if len(image_array.shape) == 3:
    #             gray = np.mean(image_array, axis=2).astype(np.float64)
    #         else:
    #             gray = image_array.astype(np.float64)
    #
    #         h, w = gray.shape
    #
    #         threshold = filters.threshold_otsu(gray)
    #         binary = gray < threshold  # True там, где лёгкие
    #
    #         binary = morphology.binary_opening(binary, morphology.disk(3))
    #         binary = morphology.binary_closing(binary, morphology.disk(8))
    #         binary = morphology.remove_small_objects(binary, min_size=1000)
    #
    #         labeled, num_features = ndimage.label(binary)
    #
    #         if num_features == 0:
    #             raise ValueError("Лёгкие не найдены")
    #
    #         sizes = ndimage.sum(binary, labeled, range(1, num_features + 1))
    #         if len(sizes) >= 2:
    #             top_two_labels = np.argsort(sizes)[-2:] + 1  # метки с 1
    #         else:
    #             top_two_labels = [np.argmax(sizes) + 1]  # fallback: только одно
    #
    #         lung_mask = np.isin(labeled, top_two_labels)
    #
    #         rows = np.any(lung_mask, axis=1)
    #         cols = np.any(lung_mask, axis=0)
    #
    #         if not np.any(rows) or not np.any(cols):
    #             raise ValueError("Лёгкие не найдены")
    #
    #         rmin, rmax = np.where(rows)[0][[0, -1]]
    #         cmin, cmax = np.where(cols)[0][[0, -1]]
    #
    #         pad_h = max(20, int(h * 0.1))
    #         pad_w = max(20, int(w * 0.1))
    #
    #         rmin = max(0, rmin - pad_h)
    #         rmax = min(h, rmax + pad_h)
    #         cmin = max(0, cmin - pad_w)
    #         cmax = min(w, cmax + pad_w)
    #
    #         if len(image_array.shape) == 3:
    #             cropped = image_array[rmin:rmax, cmin:cmax, :]
    #         else:
    #             cropped = image_array[rmin:rmax, cmin:cmax]
    #
    #         if len(cropped.shape) == 2:
    #             cropped = np.stack([cropped] * 3, axis=-1)
    #
    #         return cropped
    #
    #     except Exception as e:
    #         print(f"[WARNING] Lung crop failed, using original image. Reason: {e}")
    #         if len(image_array.shape) == 2:
    #             return np.stack([image_array] * 3, axis=-1)
    #         return image_array

    def _enable_dropout_only(self):
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.train()
            else:
                module.eval()

    def _disable_dropout(self):
        self.model.eval()

    def preprocess_image(self, image_bytes: bytes, is_dicom: bool = False):
        if is_dicom:
            dicom_data = pydicom.dcmread(io.BytesIO(image_bytes))
            pixel_array = dicom_data.pixel_array

            if pixel_array.dtype != np.uint8:
                pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min()) * 255
                pixel_array = pixel_array.astype(np.uint8)

            if len(pixel_array.shape) == 2:
                pixel_array = np.stack([pixel_array] * 3, axis=-1)

            image_array = pixel_array
        else:
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            image_array = np.array(image)

        # ROI CROPPING (DISABLED)
        # Чтобы включить, раскомментируйте следующую строку:
        # image_array = self.crop_to_lungs(image_array)

        processed_image = Image.fromarray(image_array)
        tensor = self.transform(processed_image).unsqueeze(0).to(self.device)
        return tensor, image_array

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
        if mc_dropout_samples is None:
            mc_dropout_samples = self.mc_dropout_samples

        file_format = self._detect_file_format(image_bytes)
        is_dicom = (file_format == 'dicom')

        tensor, image_array = self.preprocess_image(image_bytes, is_dicom=is_dicom)

        self._disable_dropout()
        with torch.no_grad():
            outputs = self.model(tensor)
            mean_probs_eval = torch.softmax(outputs, dim=1)[0]
            pred_idx = torch.argmax(mean_probs_eval).item()
            confidence = float(mean_probs_eval[pred_idx].item())

        uncertainty = 0.0
        if use_mc_dropout and mc_dropout_samples > 0:
            self._enable_dropout_only()
            predictions = []

            with torch.no_grad():
                for _ in range(mc_dropout_samples):
                    outputs = self.model(tensor)
                    probs = torch.softmax(outputs, dim=1)[0]
                    predictions.append(probs)

            self._disable_dropout()

            stacked = torch.stack(predictions)  # shape: (N, 2)
            std_probs = torch.std(stacked, dim=0)

            uncertainty_val = float(std_probs[pred_idx].item())
            if math.isnan(uncertainty_val) or math.isinf(uncertainty_val):
                uncertainty = 0.0
            else:
                uncertainty = round(uncertainty_val, 4)

        self._disable_dropout()
        targets = [ClassifierOutputTarget(pred_idx)]
        grayscale_cam = self.cam(input_tensor=tensor, targets=targets)[0]

        original_image = Image.fromarray(image_array).resize((224, 224))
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
            "uncertainty": uncertainty if (use_mc_dropout and mc_dropout_samples > 0) else None,
            "probabilities": {
                "NORMAL": round(mean_probs_eval[0].item(), 4),
                "PNEUMONIA": round(mean_probs_eval[1].item(), 4)
            },
            "heatmap_base64": heatmap_base64,
            "original_image_base64": original_base64
        }

        if use_mc_dropout and mc_dropout_samples > 0 and uncertainty > 0.1:
            result["warning"] = "⚠️ ВЫСОКАЯ НЕОПРЕДЕЛЕННОСТЬ: Требуется осмотр врача"

        return result