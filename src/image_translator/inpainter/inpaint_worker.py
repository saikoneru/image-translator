"""
Inpaint Worker with BaseWorker Interface
Uses SimpleLama for object removal via bounding boxes or polygons.
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from simple_lama_inpainting import SimpleLama
from PIL import Image, ImageDraw
import numpy as np
from scipy import ndimage
import torch
import io, json, base64, traceback, os, uvicorn
from abc import ABC, abstractmethod
from typing import Dict, Any, List


# ======================================================
# 🧩 Base Worker Interface
# ======================================================
class BaseWorker(ABC):
    @abstractmethod
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        pass

    @abstractmethod
    def validate_input(self, input_data: Dict[str, Any]) -> bool:
        pass

    @abstractmethod
    def validate_output(self, output_data: Dict[str, Any]) -> bool:
        pass


# ======================================================
# 🧠 Inpaint Worker Implementation
# ======================================================
class InpaintWorker(BaseWorker):
    def __init__(self):
        # 本机只有 6G 显存且已被 layout（Hi-SAM）占用，inpainter 强制走 CPU，
        # 避免与 layout 抢显存导致 CUDA OOM。可用 INPAINT_DEVICE 覆盖。
        device = torch.device(os.getenv("INPAINT_DEVICE", "cpu"))
        self.model = SimpleLama(device=device)
        print(f"✅ SimpleLama model initialized on {device}")

    # --------------------------
    # Validation
    # --------------------------
    def validate_input(self, input_data: Dict[str, Any]) -> bool:
        return (
            "image" in input_data
            and isinstance(input_data["image"], Image.Image)
            and "boxes" in input_data
            and isinstance(input_data["boxes"], list)
        )

    def validate_output(self, output_data: Dict[str, Any]) -> bool:
        return "inpainted_image_base64" in output_data

    # --------------------------
    # Core Processing Logic
    # --------------------------
    def inpaint_with_boxes(self, image: Image.Image, boxes: List[Any]) -> Image.Image:
        """Inpaint an image using bounding boxes or polygons."""
        mask = Image.new("L", image.size, 0)
        draw = ImageDraw.Draw(mask)

        for box in boxes:
            if isinstance(box, (list, tuple, np.ndarray)) and len(box) > 0:
                # Polygon mask
                poly_points = [(float(x), float(y)) for x, y in box]
                draw.polygon(poly_points, fill=255)
            else:
                # Bounding box mask (x_min, y_min, x_max, y_max)
                try:
                    x_min, y_min, x_max, y_max = map(float, box)
                    draw.rectangle([x_min, y_min, x_max, y_max], fill=255)
                except Exception:
                    continue

        # 膨胀 mask：OCR 框常偏紧，字母下伸/边缘未被覆盖会留下擦除残留
        # （在译图里表现为多余的深色小点，被误认成「圆点」）。向外扩张若干像素确保擦净。
        dilate = int(os.getenv("INPAINT_MASK_DILATE", "10"))
        if dilate > 0:
            arr = np.array(mask) > 0
            arr = ndimage.binary_dilation(arr, iterations=dilate)
            mask = Image.fromarray((arr * 255).astype(np.uint8), mode="L")

        return self.model(image, mask)

    # --------------------------
    # Unified Process Interface
    # --------------------------
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.validate_input(input_data):
            raise ValueError("Invalid input for InpaintWorker")

        image = input_data["image"]
        boxes = input_data["boxes"]

        result_img = self.inpaint_with_boxes(image, boxes)

        buf = io.BytesIO()
        result_img.save(buf, format="PNG")
        img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        output = {"inpainted_image_base64": img_b64}

        if not self.validate_output(output):
            raise ValueError("Invalid output from InpaintWorker")

        return output


# ======================================================
# 🚀 FastAPI Integration
# ======================================================
app = FastAPI(title="Inpaint Worker with BaseWorker")
worker = InpaintWorker()


@app.post("/inpaint")
async def inpaint_endpoint(file: UploadFile = File(...), boxes_json: str = Form(...)):
    try:
        img_bytes = await file.read()
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        boxes = json.loads(boxes_json)

        input_data = {"image": image, "boxes": boxes}
        result = worker.process(input_data)

        return JSONResponse(content=result)

    except Exception as e:
        print("❌ Inpaint Worker Error:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    return {"status": "Inpaint Worker running", "model": "SimpleLama"}


if __name__ == "__main__":
    host = os.getenv("WORKER_HOST", "0.0.0.0")
    port = int(os.getenv("WORKER_PORT", "8003"))
    log_level = os.getenv("LOG_LEVEL", "debug")

    uvicorn.run(app, host=host, port=port, log_level=log_level, reload=False)
