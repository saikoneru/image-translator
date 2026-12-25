from abc import ABC, abstractmethod
from typing import Dict, Any, List
from fastapi import FastAPI, UploadFile
from fastapi.responses import JSONResponse
from paddleocr import PaddleOCR
from PIL import Image
import functools
import io
from queue import Queue
from threading import Thread, Event
import numpy as np
import os
import gc
import tempfile
import unicodedata
import uvicorn
import cv2

# =====================================================
# Base Worker Interface (Unified)
# =====================================================
class BaseWorker(ABC):
    @abstractmethod
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process input and return standardized output.

        Args:
            input_data: Dictionary with worker-specific input data.

        Returns:
            Dictionary with standardized output format.
        """
        pass

    @abstractmethod
    def validate_input(self, input_data: Dict[str, Any]) -> bool:
        """Validate input format"""
        pass

    @abstractmethod
    def validate_output(self, output_data: Dict[str, Any]) -> bool:
        """Validate output format"""
        pass


# =====================================================
# PaddleOCR Model Manager (Threaded)
# =====================================================
class PaddleOCRModelManager:
    def __init__(self, num_workers, model_factory):
        self._model_factory = model_factory
        self._queue = Queue()
        self._workers = []
        self._model_initialized_event = Event()

        for _ in range(num_workers):
            worker = Thread(target=self._worker, daemon=True)
            worker.start()
            self._model_initialized_event.wait()
            self._model_initialized_event.clear()
            self._workers.append(worker)

    def predict(self, *args, **kwargs):
        result_queue = Queue(maxsize=1)
        self._queue.put((args, kwargs, result_queue))
        success, payload = result_queue.get()
        if success:
            return payload
        else:
            raise payload

    def close(self):
        for _ in self._workers:
            self._queue.put(None)
        for worker in self._workers:
            worker.join()

    def _worker(self):
        model = self._model_factory()
        self._model_initialized_event.set()
        while True:
            item = self._queue.get()
            if item is None:
                break
            args, kwargs, result_queue = item
            try:
                result = model.ocr(*args, **kwargs)
                result_queue.put((True, result))
            except Exception as e:
                result_queue.put((False, e))
            finally:
                # PaddleOCR 跨请求会累积内存（原生分配不释放），触发 Python GC 尽量回收
                # Python 侧对象，降低长时间批量运行时的内存增长 / 硬崩概率。
                gc.collect()
                self._queue.task_done()


# =====================================================
# CJK 短语空格恢复（zh/ja 电商图里设计师加的视觉分隔）
# =====================================================
def recover_cjk_spaces(img_arr: np.ndarray, text: str, box) -> str:
    """从行裁剪图的几何空隙恢复 OCR 吞掉的 CJK 短语间空格。

    只对 zh/ja 为主的行生效（韩文/拉丁文空格是正字法，OCR 本就保留，不动）。
    纯图像几何，语言无关：列投影找空隙，显著大于普通字符间隙的判定为短语分隔。
    判据：gap 同时 >= 0.15*估计字宽（行跨度/字数，抗笔画合并）和 3px，
          且在有 >=2 个 gap 时需 > 3 倍“正常 gap”（下半区中位数，抗离群）。
    守卫：(1) 不断开两侧都非 CJK 的位置（保护拉丁/数字 token 内部，如 HIFI、120、8.8）；
          (2) 不在标点旁断开（避免逗号/句号前出现空格）。
    """
    nonspace = [c for c in text if not c.isspace()]
    if not nonspace:
        return text
    cjk = sum(1 for c in nonspace
              if ("\u4e00" <= c <= "\u9fff") or ("\u3040" <= c <= "\u30ff"))
    if cjk / len(nonspace) < 0.5:
        return text

    pts = np.array(box, dtype=int)
    x0, y0 = int(pts[:, 0].min()), int(pts[:, 1].min())
    x1, y1 = int(pts[:, 0].max()), int(pts[:, 1].max())
    pad = 2
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
    x1 = min(img_arr.shape[1], x1 + pad); y1 = min(img_arr.shape[0], y1 + pad)
    crop = img_arr[y0:y1, x0:x1]
    if crop.size == 0:
        return text

    # 极性自适应：文字是少数类，取文字=高的二值化
    dark = (crop < 128).mean()
    bw = crop < 128 if dark < 0.5 else crop > 128
    col_has_ink = bw.any(axis=0)

    # 找 ink runs（连续有墨迹的列段）
    runs = []
    s = None
    for i, v in enumerate(col_has_ink):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i - 1)); s = None
    if s is not None:
        runs.append((s, len(col_has_ink) - 1))
    if len(runs) < 2:
        return text

    gaps = [(runs[i][1] + 1, runs[i + 1][0] - 1) for i in range(len(runs) - 1)]
    gap_w = [b - a + 1 for a, b in gaps]

    ink_left, ink_right = runs[0][0], runs[-1][1]
    span = max(1, ink_right - ink_left)
    core = nonspace
    # 估计字宽 = 行跨度 / 字数（不用 run 中位宽，字符笔画合并时后者会被严重高估）
    est_char_w = span / len(core)
    # 正常 gap = 下半区 gap 的中位数（抗短语 gap 这个离群值把基准拉高）
    sorted_gaps = sorted(gap_w)
    normal_gap = float(np.median(sorted_gaps[:max(1, (len(sorted_gaps) + 1) // 2)])) \
        if sorted_gaps else 0.0

    T_CHAR = 0.15      # gap 至少达到估计字宽的 15%
    T_ABS = 3.0        # 绝对下限（px）
    RATIO = 3.0        # 有多个 gap 时，短语 gap 需 > 3 倍正常 gap

    def _is_cjk(ch):
        return ("\u4e00" <= ch <= "\u9fff") or ("\u3040" <= ch <= "\u30ff")

    def _is_punct(ch):
        return unicodedata.category(ch).startswith("P")

    insert_ks = set()  # 第 k 个非空字符之后插空格
    for (ga, gb) in gaps:
        w = gb - ga + 1
        if w < T_ABS or w < T_CHAR * est_char_w:
            continue
        # 只有一个 gap 时无法做相对比较，靠字宽比例兜底
        if len(gap_w) >= 2 and w <= RATIO * normal_gap:
            continue
        k = round((ga - ink_left) / span * len(core))
        k = max(1, min(len(core) - 1, k))
        # token 守卫：不断开两侧都非 CJK 的位置（保护拉丁/数字 token 内部）
        if (not _is_cjk(core[k - 1])) and (not _is_cjk(core[k])):
            continue
        # 标点守卫：不在标点旁断开
        if _is_punct(core[k - 1]) or _is_punct(core[k]):
            continue
        insert_ks.add(k)
    # 重建：只在几何确认的分隔位置（insert_ks）保留/插入空格；
    # OCR 原生但非分隔位置的空格（如拉丁→CJK 的自然间距 "HIFI 级"）一律净化掉，
    # 否则翻译阶段会把 "HIFI 级音质体验" 误拆成 "HIFI" + "级音质体验"。
    out = []
    cnt = 0  # 已输出的非空字符数
    i = 0
    remaining = set(insert_ks)
    while i < len(text):
        c = text[i]
        if c.isspace():
            # 原生空格：仅当正好落在待分隔位置才保留一个
            if cnt in remaining:
                out.append(" ")
                remaining.discard(cnt)
            # 消耗掉此处连续空白
            while i < len(text) and text[i].isspace():
                i += 1
            continue
        out.append(c)
        cnt += 1
        i += 1
        if cnt in remaining:
            out.append(" ")
            remaining.discard(cnt)
    return "".join(out)


# =====================================================
# PaddleOCR Worker (Implements BaseWorker)
# =====================================================
class PaddleOCRWorker(BaseWorker):
    def __init__(self, num_workers: int = 1, lang: str = "en"):
        self.ocr_manager = PaddleOCRModelManager(
            num_workers=num_workers,
            model_factory=functools.partial(self._create_model, lang=lang)
        )

    def _create_model(self, lang: str):
        # Windows CPU + Paddle 3.x oneDNN 触发 PIR 执行器 bug（ConvertPirAttribute2RuntimeAttribute），
        # 本地默认关闭 mkldnn；Linux/上游可设 OCR_ENABLE_MKLDNN=1 开启加速。
        return PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            device=os.getenv("OCR_DEVICE", "gpu"),
            lang=lang,
            enable_mkldnn=os.getenv("OCR_ENABLE_MKLDNN", "0") == "1",
        )

    # ----------------------
    # BaseWorker Interface
    # ----------------------
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run OCR and return standardized results"""
        if not self.validate_input(input_data):
            raise ValueError("Invalid input format for OCRWorker")

        image_path = input_data["image_path"]
        raw_results = self.ocr_manager.predict(image_path)[0]

        # 几何恢复 OCR 吞掉的 CJK 短语间空格（zh/ja 电商图设计师加的视觉分隔）
        _img_arr = np.array(Image.open(image_path).convert("L"))

        results = []
        for poly, text, conf in zip(
            raw_results["rec_polys"], raw_results["rec_texts"], raw_results["rec_scores"]
        ):
            if conf > 0.8:
                text = recover_cjk_spaces(_img_arr, text, poly)
                results.append({"text": text, "box": poly})

        output = {"results": results}
        if not self.validate_output(output):
            raise ValueError("Invalid output format from OCRWorker")

        return output

    def validate_input(self, input_data: Dict[str, Any]) -> bool:
        """Check for required keys and valid image path"""
        return isinstance(input_data, dict) and "image_path" in input_data and os.path.exists(input_data["image_path"])

    def validate_output(self, output_data: Dict[str, Any]) -> bool:
        """Check output contains 'results' as a list of dicts"""
        if not isinstance(output_data, dict):
            return False
        results = output_data.get("results", [])
        return isinstance(results, list) and all(
            isinstance(r, dict) and "text" in r and "box" in r for r in results
        )


# =====================================================
# FastAPI App
# =====================================================
app = FastAPI(title="PaddleOCR Worker")

ocr_worker = PaddleOCRWorker(num_workers=1, lang=os.getenv("OCR_LANG", "en"))


@app.post("/ocr")
async def ocr_endpoint(file: UploadFile):
    try:
        img_bytes = await file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        tmp_path = os.path.join(tempfile.gettempdir(), "tmp_image.png")
        img.save(tmp_path)

        input_data = {"image_path": tmp_path}
        output_data = ocr_worker.process(input_data)

        # Convert numpy arrays to lists
        for r in output_data["results"]:
            if isinstance(r.get("box"), np.ndarray):
                r["box"] = r["box"].tolist()

        return JSONResponse(content=output_data)

    except Exception as e:
        print("Error during OCR processing:", str(e))
        return JSONResponse(content={"error": str(e)}, status_code=500)


# =====================================================
# Run Server
# =====================================================
if __name__ == "__main__":
    host = os.getenv("WORKER_HOST", "0.0.0.0")
    port = int(os.getenv("WORKER_PORT", "8001"))
    log_level = os.getenv("LOG_LEVEL", "debug")

    uvicorn.run(app, host=host, port=port, reload=False, log_level=log_level)
