from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.responses import Response
import httpx
from PIL import Image
import io, base64, json, os, tempfile, subprocess, asyncio
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from image_translator.utils import (merge_translations_smart, draw_paragraphs_polys,
                                    classify_preserved_lines, ocr_angle_for_box)
from sse_starlette.sse import EventSourceResponse
import numpy as np

app = FastAPI(title="Unified Document Translator")
REQUEST_TIMEOUT = 300

WORKER_URLS = {
    "ocr": os.getenv("OCR_WORKER_URL", "http://i13hpc69:8001/ocr"),
    "segment": os.getenv("SEGMENT_WORKER_URL", "http://i13hpc69:8002/segment"),
    "inpaint": os.getenv("INPAINT_WORKER_URL", "http://i13hpc69:8003/inpaint"),
    "translate": os.getenv("TRANSLATE_WORKER_URL", "http://i13hpc69:8004/translate"),
    "multimodal_translate": os.getenv("MULTIMODAL_TRANSLATE_WORKER_URL", "http://i13hpc69:8006/multimodal_translate"),
    "layout": os.getenv("LAYOUT_WORKER_URL", "http://i13hpc69:8005/detect_layout"),
}

# ---------------------- IMAGE TRANSLATION ---------------------- #

async def translate_image_bytes(
    img_bytes: bytes,
    src_lang: str,
    tgt_lang: str,
    client: httpx.AsyncClient
) -> bytes:
    """Translate image by OCR, layout analysis, translation, and inpainting."""
    
    original = Image.open(io.BytesIO(img_bytes))
    has_transparency = original.mode in ("RGBA", "LA") or (
        original.mode == "P" and "transparency" in original.info
    )

    # 1. OCR
    ocr = (await client.post(
        WORKER_URLS["ocr"],
        files={"file": ("image.png", img_bytes)},
        timeout=REQUEST_TIMEOUT
    )).json()["results"]

    if not ocr or all(not (r.get("text") or "").strip() for r in ocr):
        return img_bytes

    # 2. Layout detection
    layout_resp = await client.post(
        WORKER_URLS["layout"],
        files={
            "file": ("image.png", img_bytes),
            "ocr_results_json": (None, json.dumps(ocr))
        },
        timeout=REQUEST_TIMEOUT
    )
    layout_resp.raise_for_status()
    layout = layout_resp.json()

    # 2b. 判定「保留原文」行（金额/纯数字、商品本体文字）：这些行不擦除、不重绘。
    preserve_set = classify_preserved_lines(layout.get("paragraphs", []))
    # layout 把框归一化成轴对齐会丢失旋转角；从原始 OCR 框恢复每行倾角（渲染时跟随）。
    angle_map = {}
    for _pi, _para in enumerate(layout.get("paragraphs", [])):
        for _li, _line in enumerate(_para):
            angle_map[(_pi, _li)] = ocr_angle_for_box(_line.get("box"), ocr)
    # 小徽章背景保留：小框文字（如 44.png 白底圆圈里的 NEW）若整体 inpaint 会把圆形
    # 背景擦糊变形。对这类小框跳过 inpaint、保留原背景，只在其上重绘译文（译文会覆盖原文）。
    keep_bg_set = set()
    if os.environ.get("BADGE_KEEP_BG", "1") not in ("0", "false", "False"):
        _max_area = float(os.environ.get("BADGE_BG_MAX_AREA", "5000"))
        for _pi, _para in enumerate(layout.get("paragraphs", [])):
            for _li, _line in enumerate(_para):
                if (_pi, _li) in preserve_set:
                    continue
                _b = _line.get("box")
                if not _b:
                    continue
                _ba = np.asarray(_b, dtype=np.float32)
                _area = float((_ba[:, 0].max() - _ba[:, 0].min()) * (_ba[:, 1].max() - _ba[:, 1].min()))
                _t = (_line.get("text") or "").strip()
                if 0 < _area <= _max_area and len(_t) <= 8:
                    keep_bg_set.add((_pi, _li))

    # 3. 扁平化所有 OCR 行（layout 已按阅读顺序排序）：每行独立翻译 + 全图合并翻译兜底。
    flat_lines = []  # (para_idx, li, line)
    for para_idx, ocr_para in enumerate(layout.get("paragraphs", [])):
        for li, line in enumerate(ocr_para):
            if (line.get("text") or "").strip():
                flat_lines.append((para_idx, li, line))

    all_texts = []
    all_boxes = []
    # tasks 与 all_texts 一一对应：(kind, para_idx, line_idx)
    tasks = []
    for pi, li, line in flat_lines:
        tasks.append(("line", pi, li))
        all_texts.append((line.get("text") or "").strip())
        all_boxes.append(line.get("box"))
    # 全图合并翻译：所有行按阅读顺序用换行连接。DeepL 会保留换行（正常文本行数对齐），
    # 且能借助相邻行语义补全被图形遮挡的残缺 OCR（如 "ew 22% OF" + "Today Only"）。
    # 不依赖 layout 的段落分组——layout 对两行徽章有时合一段、有时分两段，不稳定，
    # 按段合并会让分两段的图丢失上下文、残缺行显示原文。
    if len(flat_lines) > 1:
        tasks.append(("global", -1, None))
        all_texts.append("\n".join((line.get("text") or "").strip()
                                   for _, _, line in flat_lines))
        all_boxes.append(None)

    # 4. Batch translation (Phase 3: 传 boxes 让 worker 生成短候选)
    translated = []
    candidates = []
    if all_texts:
        resp = await client.post(
            WORKER_URLS["multimodal_translate"],
            files={"file": ("image.png", img_bytes)},
            data={
                "texts_json": json.dumps(all_texts),
                "src_lang": src_lang,
                "tgt_lang": tgt_lang,
                "boxes_json": json.dumps(all_boxes)
            },
            timeout=REQUEST_TIMEOUT
        )
        resp.raise_for_status()
        rj = resp.json()
        translated = rj["translations"]
        candidates = rj.get("candidates") or []

    # 索引译文：(para_idx, "line", li) / (-1, "global", None) -> (译文, 候选)
    trans_map = {}
    for i, (kind, pi, li) in enumerate(tasks):
        trans_map[(pi, kind, li)] = (
            translated[i] if i < len(translated) else "",
            (candidates[i] if candidates and i < len(candidates) else None),
        )

    global_trans, global_cands = trans_map.get((-1, "global", None), (None, None))
    global_lines = global_trans.split("\n") if isinstance(global_trans, str) else []
    global_cand_parts = [
        (c.split("\n") if isinstance(c, str) else [str(c)]) for c in (global_cands or [])
    ]
    # (para_idx, li) -> flat 全局索引，用于取全图合并译文的对应行
    gi_of = {(pi, li): g for g, (pi, li, _) in enumerate(flat_lines)}

    def _effective(trans, orig):
        """译文是否有效：非空且不是原文原样回显（残缺 OCR 独立翻译常返回原文）。"""
        t = (trans or "").strip()
        return bool(t) and t != (orig or "").strip()

    # 5. 回填到行结构：每行优先取「全图合并译文按换行拆分」的对应行（上下文补全残缺）；
    #    该行拆不出/无效时回退独立译文；独立也失败则用全局任一有效行兜底，杜绝英文原文
    #    原样留在译图。group_indices 锚定原行索引，渲染时逐行原位绘制，不合并。
    merged_paragraphs = []
    for para_idx, ocr_para in enumerate(layout.get("paragraphs", [])):
        merged_with_translations = []
        for li, line in enumerate(ocr_para):
            text = (line.get("text") or "").strip()
            if not text:
                continue
            gi = gi_of.get((para_idx, li))
            ind_trans, ind_cands = trans_map.get((para_idx, "line", li), ("", None))

            chosen_text = ind_trans if _effective(ind_trans, text) else text
            chosen_cands = ind_cands or [chosen_text]

            if gi is not None and gi < len(global_lines) and _effective(global_lines[gi], text):
                chosen_text = global_lines[gi].strip()
                chosen_cands = []
                for parts in global_cand_parts:
                    chosen_cands.append(parts[gi].strip()
                                        if gi < len(parts) and parts[gi].strip()
                                        else chosen_text)
                if not chosen_cands:
                    chosen_cands = [chosen_text]
            elif not _effective(chosen_text, text):
                for gl in global_lines:
                    if _effective(gl, text):
                        chosen_text = gl.strip()
                        chosen_cands = [chosen_text]
                        break

            # 保留行：金额/纯数字、商品本体文字不翻译，直接用原文。
            if (para_idx, li) in preserve_set:
                chosen_text = text
                chosen_cands = [text]

            merged_with_translations.append({
                "merged_text": chosen_text,
                "merged_box": line.get("box"),
                "group_indices": [li],
                "candidates": chosen_cands,
            })

        ocr_para_copy = [line.copy() for line in ocr_para]
        merged_result = merge_translations_smart(merged_with_translations, ocr_para_copy)
        # 透传「保留」标记与原始 OCR 倾角到渲染层：保留行跳过译文绘制；
        # 非保留行用 src_angle 跟随原图旋转（layout 轴对齐框已丢失角度）。
        for li, line in enumerate(merged_result):
            if (para_idx, li) in preserve_set:
                line["preserve"] = True
            line["src_angle"] = angle_map.get((para_idx, li), 0.0)
        merged_paragraphs.append(merged_result)

    # 6. Inpaint original text regions
    # inpaint 用水平扩展后的框：OCR 框对被图形遮挡的残缺文字（如徽章尖角挡住的
    # 首/尾字母）偏紧，未覆盖部分会留下擦除残留——译图上的红/深色疙瘩，曾被用户
    # 误认成「多了个圆点」。左右各扩一段确保首尾字母被擦净；垂直方向仍由
    # INPAINT_MASK_DILATE 膨胀覆盖字母下伸。
    def _h_expand(box, px=22):
        pts = [(float(x), float(y)) for x, y in box]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
        return [[x0 - px, y0], [x1 + px, y0], [x1 + px, y1], [x0 - px, y1]]

    # 保留行（金额/商品本体文字）不擦除：原图像素直接留下，后续也不重绘。
    # 小徽章（keep_bg）：不跳过擦除，而是用「缩小框」只擦文字核心——既擦掉原文避免
    # 残留（35 的「仅此一天」/44 的 NEW），又保留徽章背景边缘不被擦糊变形（44 白底圆圈）。
    def _shrink(box, ratio=0.12, min_margin=2):
        pts = [(float(x), float(y)) for x, y in box]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
        w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
        m = max(min_margin, int(min(w, h) * ratio))
        return [[x0 + m, y0 + m], [x1 - m, y0 + m], [x1 - m, y1 - m], [x0 + m, y1 - m]]

    inpaint_boxes = []
    for pi, para in enumerate(layout.get("paragraphs", [])):
        for li, line in enumerate(para):
            if (pi, li) in preserve_set:
                continue
            b = line.get("box")
            if not b:
                continue
            if (pi, li) in keep_bg_set:
                inpaint_boxes.append(_shrink(b))
            else:
                box = _h_expand(b)
                # 中文原图无降部，inpaint 框底部略收：服务端 mask 会膨胀约 10px，不收的话
                # 会吃到文字正下方的装饰光条/分隔线并擦糊（如 41 的金色光条）。
                if (src_lang or "").upper() in ("ZH", "CHINESE", "ZH-CN"):
                    pts = [(float(x), float(y)) for x, y in box]
                    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                    x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
                    clip = min(6, max(0, int((y1 - y0) * 0.12)))
                    if clip > 0 and y1 - clip > y0:
                        y1 = y1 - clip
                        box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                inpaint_boxes.append(box)

    inpaint_resp = await client.post(
        WORKER_URLS["inpaint"],
        files={"file": ("image.png", img_bytes)},
        data={"boxes_json": json.dumps(inpaint_boxes)},
        timeout=REQUEST_TIMEOUT
    )
    inpaint_resp.raise_for_status()
    inpaint = inpaint_resp.json()

    inpainted = Image.open(io.BytesIO(base64.b64decode(inpaint["inpainted_image_base64"])))
    if has_transparency:
        inpainted = inpainted.convert("RGBA")

    # 7. Draw translated text
    base = original.convert("RGBA" if has_transparency else "RGB")
    result = draw_paragraphs_polys(inpainted.copy(), merged_paragraphs, base)

    buf = io.BytesIO()
    result.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------- PPTX TRANSLATION HELPERS ---------------------- #

async def call_translate_api(texts, src, tgt, client):
    """Call translation API for text array."""
    if not texts:
        return []
    resp = await client.post(
        WORKER_URLS["translate"],
        data={"texts_json": json.dumps(texts), "src_lang": src, "tgt_lang": tgt}
    )
    data = resp.json()
    return data.get("translations") or data.get("results") or data.get("translated_texts") or []

def merge_translated_paragraph(paragraph, translated):
    """Replace paragraph text with translation."""
    full_translation = "\n".join(translated) if isinstance(translated, list) else translated
    paragraph.text = full_translation

async def process_text_frame(text_frame, src, tgt, client):
    """Translate all paragraphs in a text frame."""
    for p in text_frame.paragraphs:
        lines = p.text.split("\n")
        if any(lines):
            t = await call_translate_api(lines, src, tgt, client)
            merge_translated_paragraph(p, t)

async def process_table(table, src, tgt, client):
    """Translate all cells in a table."""
    for row in table.rows:
        for cell in row.cells:
            if hasattr(cell, "text_frame"):
                await process_text_frame(cell.text_frame, src, tgt, client)

async def translate_image_shape(shape, src, tgt, client):
    """Translate image embedded in shape."""
    try:
        orig = shape.image.blob
        new = await translate_image_bytes(orig, src, tgt, client)
        stream = io.BytesIO(new)
        image_part, rId = shape.part.get_or_add_image_part(stream)
        shape._element.blipFill.blip.rEmbed = rId
    except Exception:
        pass

async def process_shape(shape, src, tgt, client, translate_images=True):
    """Recursively process shape and translate content."""
    if getattr(shape, "has_text_frame", False):
        await process_text_frame(shape.text_frame, src, tgt, client)
    elif shape.shape_type == MSO_SHAPE_TYPE.TABLE:
        await process_table(shape.table, src, tgt, client)
    elif getattr(shape, "image", None) and translate_images:
        await translate_image_shape(shape, src, tgt, client)
    elif shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for shp in shape.shapes:
            await process_shape(shp, src, tgt, client, translate_images)

async def convert_pptx_to_pdf(pptx_bytes: bytes) -> bytes:
    """Convert PPTX to PDF via LibreOffice."""
    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = os.path.join(tmpdir, "input.pptx")
        with open(input_path, "wb") as f:
            f.write(pptx_bytes)

        output_dir = os.path.join(tmpdir, "output")
        os.makedirs(output_dir, exist_ok=True)

        result = subprocess.run(
            ["libreoffice", "--headless", "--convert-to", "pdf",
             "--outdir", output_dir, input_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False
        )

        if result.returncode != 0:
            raise Exception(f"LibreOffice conversion failed: {result.stderr.decode()}")

        pdf_path = os.path.join(output_dir, "input.pdf")
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not generated at {pdf_path}")

        with open(pdf_path, "rb") as f:
            return f.read()

async def translate_pptx_bytes(
    pptx_bytes: bytes,
    src: str,
    tgt: str,
    client: httpx.AsyncClient,
    translate_master=True,
    translate_images=True
) -> bytes:
    """Translate PPTX file content."""
    prs = Presentation(io.BytesIO(pptx_bytes))

    # Translate masters and layouts
    if translate_master:
        masters = {id(slide.slide_layout.slide_master): slide.slide_layout.slide_master
                   for slide in prs.slides}.values()
        for m in masters:
            for shape in m.shapes:
                await process_shape(shape, src, tgt, client, translate_images)
            for layout in m.slide_layouts:
                for shape in layout.shapes:
                    await process_shape(shape, src, tgt, client, translate_images)

    # Translate slides
    for slide in prs.slides:
        for shape in slide.shapes:
            await process_shape(shape, src, tgt, client, translate_images)

    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


# ---------------------- ENDPOINTS ---------------------- #

@app.post("/translate/image")
async def translate_image(file: UploadFile, src_lang: str = Form(...), tgt_lang: str = Form(...)):
    """Translate an image file."""
    img = await file.read()
    async with httpx.AsyncClient() as c:
        out = await translate_image_bytes(img, src_lang, tgt_lang, c)
    return Response(content=out, media_type="image/png")

@app.post("/translate/pptx")
async def translate_pptx(
    file: UploadFile,
    src_lang: str = Form(...),
    tgt_lang: str = Form(...),
    output_format: str = Form("pdf"),
    translate_master: bool = Form(True),
    translate_images: bool = Form(True)
):
    """Translate a PPTX file and return as PDF or PPTX."""
    pptx = await file.read()
    async with httpx.AsyncClient() as client:
        translated = await translate_pptx_bytes(
            pptx, src_lang, tgt_lang, client, translate_master, translate_images
        )

    if output_format.lower() == "pdf":
        pdf = await convert_pptx_to_pdf(translated)
        return Response(
            content=pdf,
            media_type="application/pdf",
            headers={"Content-Disposition": f"attachment; filename={file.filename.replace('.pptx','_translated.pdf')}"}
        )

    return Response(
        content=translated,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation"
    )

@app.post("/translate/auto")
async def translate_auto(
    file: UploadFile,
    src_lang: str = Form(...),
    tgt_lang: str = Form(...),
    output_format: str = Form("auto"),
    translate_master: bool = Form(True),
    translate_images: bool = Form(True)
):
    """Auto-detect file type and translate."""
    name = file.filename.lower()

    if name.endswith((".png", ".jpg", ".jpeg", ".gif", ".bmp")):
        return await translate_image(file, src_lang, tgt_lang)

    if name.endswith(".pptx"):
        fmt = "pdf" if output_format == "auto" else output_format
        return await translate_pptx(file, src_lang, tgt_lang, fmt, translate_master, translate_images)

    raise HTTPException(400, "Unsupported file type")

@app.post("/translate/pptx/sse")
async def translate_pptx_sse(
    file: UploadFile,
    src_lang: str = Form(...),
    tgt_lang: str = Form(...),
    translate_master: bool = Form(True),
    translate_images: bool = Form(True)
):
    """Translate PPTX with Server-Sent Events progress updates."""
    pptx_bytes = await file.read()

    async def event_stream():
        try:
            prs = Presentation(io.BytesIO(pptx_bytes))
            total = len(prs.slides)

            yield {
                "event": "status",
                "data": json.dumps({"status": "started", "total_slides": total})
            }
            await asyncio.sleep(0)

            async with httpx.AsyncClient() as client:
                # Translate masters
                if translate_master:
                    yield {"event": "status", "data": json.dumps({"status": "processing_masters"})}
                    await asyncio.sleep(0)

                    masters = {id(slide.slide_layout.slide_master): slide.slide_layout.slide_master
                               for slide in prs.slides}.values()
                    for master in masters:
                        for shape in master.shapes:
                            await process_shape(shape, src_lang, tgt_lang, client, translate_images)
                        for layout in master.slide_layouts:
                            for shape in layout.shapes:
                                await process_shape(shape, src_lang, tgt_lang, client, translate_images)

                # Translate slides with progress
                for idx, slide in enumerate(prs.slides):
                    slide_no = idx + 1

                    yield {
                        "event": "progress",
                        "data": json.dumps({"slide": slide_no, "total": total})
                    }
                    await asyncio.sleep(0)

                    for shape in slide.shapes:
                        await process_shape(shape, src_lang, tgt_lang, client, translate_images)

                    # Convert to PDF and send
                    buf = io.BytesIO()
                    prs.save(buf)
                    pdf_bytes = await convert_pptx_to_pdf(buf.getvalue())
                    pdf_b64 = base64.b64encode(pdf_bytes).decode("utf-8")

                    yield {
                        "event": "slide",
                        "data": json.dumps({
                            "slide": slide_no,
                            "total": total,
                            "file_base64": pdf_b64,
                            "format": "pdf"
                        }),
                    }
                    await asyncio.sleep(0)

                yield {
                    "event": "complete",
                    "data": json.dumps({"status": "completed", "total_slides": total})
                }

        except Exception as e:
            yield {"event": "error", "data": json.dumps({"error": str(e)})}

    return EventSourceResponse(
        event_stream(),
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        ping=10
    )

@app.get("/health")
async def health():
    return {"status": "healthy"}
