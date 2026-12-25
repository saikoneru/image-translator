import numpy as np
import os
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import re
from typing import List, Dict
import io
import math


# ===== 文字样式（颜色 / 阴影）可调参数，全部可用环境变量覆盖 =====
def _env_flag(name, default=True):
    v = os.getenv(name)
    return default if v is None else v.strip().lower() not in ("0", "false", "no", "off", "")

def _env_float(name, default):
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    try:
        return float(v)
    except ValueError:
        return default

# 是否启用「颜色聚类取色」（分离文字色与阴影色，修复白字变黑/黄字变绿）
TEXT_COLOR_FIX = _env_flag("TEXT_COLOR_FIX", True)
# 是否在检测到投影阴影时重绘阴影层
TEXT_SHADOW_ENABLE = _env_flag("TEXT_SHADOW_ENABLE", True)
# 阴影偏移量缩放（1.0 = 按原图估算；0 = 关闭偏移；>1 放大）
TEXT_SHADOW_OFFSET_SCALE = _env_float("TEXT_SHADOW_OFFSET_SCALE", 1.0)
# 阴影不透明度 0-255
TEXT_SHADOW_ALPHA = int(_env_float("TEXT_SHADOW_ALPHA", 220))
# 阴影高斯模糊半径；留空/auto = 按原图自动估算（硬阴影=0，软阴影≈1.5）
_raw_blur = os.getenv("TEXT_SHADOW_BLUR", "").strip()
TEXT_SHADOW_BLUR_FORCED = None
if _raw_blur and _raw_blur.lower() != "auto":
    try:
        TEXT_SHADOW_BLUR_FORCED = float(_raw_blur)
    except ValueError:
        TEXT_SHADOW_BLUR_FORCED = None

# ===== 排版自适应（折行 + 区域拟合字号）可调参数 =====
# 启用「在原 OCR 框内折行 + 搜索最大可容纳字号」。关闭则退回旧的单行缩字号。
TEXT_WRAP_FIT = _env_flag("TEXT_WRAP_FIT", True)
# 从原图文字像素估笔画粗细，粗体则自动切换粗体字体
TEXT_FONT_WEIGHT = _env_flag("TEXT_FONT_WEIGHT", True)
# 行高倍率（行距）：1.0 = 紧贴，1.2 = 默认留白
TEXT_LINE_SPACING = _env_float("TEXT_LINE_SPACING", 1.2)
# 粗体判定阈值：stroke_width / cap_height 高于此值视为粗体。
# 字重用距离变换 p90 估半笔画宽（中位数≈w/4 会低估近一半），标定：常规体≈0.08-0.10，
# 粗体≈0.14-0.19，阈值 0.12 留足间隔。
TEXT_BOLD_RATIO = _env_float("TEXT_BOLD_RATIO", 0.12)
# 字重分级阈值（笔画宽 / 字高）：粗体≥0.12，特粗≥0.17，黑≥0.23。
# 原图是特粗/黑级（Heavy/Black 展示体）时，译文自动用同级别粗体渲染，避免"看起来太细、太普通"。
TEXT_HEAVY_RATIO = _env_float("TEXT_HEAVY_RATIO", 0.17)
TEXT_BLACK_RATIO = _env_float("TEXT_BLACK_RATIO", 0.23)
# 斜体检测：从原图文字掩膜估剪切量（tan θ），绝对值≥此值视为斜体并按同角度剪切渲染。
# 正体≈0.00；常见斜体 0.15-0.25。设 0.10 避免轻微噪声误触发。
TEXT_ITALIC_ENABLE = _env_flag("TEXT_ITALIC_ENABLE", True)
TEXT_ITALIC_MIN_SHEAR = _env_float("TEXT_ITALIC_MIN_SHEAR", 0.10)
# 阴影深色门控：检测出的"阴影"亮度（luminance）高于此值 → 不是真投影/描边，
# 而是文字自身的抗锯齿边缘或金属渐变（高光白+字身金），判定为无阴影并合并取色。
# 真阴影（黑/深灰）亮度≈0；误报（粉/金/绿）亮度>140。阈值 100 留足间隔。
TEXT_SHADOW_MAX_LUM = _env_float("TEXT_SHADOW_MAX_LUM", 100)
# 智能字体族匹配：用原文在「系统已有字体」里渲染比对，选与原图文字掩膜最贴合的字体
# （不下载、不训练，只用系统已有字体）。无衬线/衬线/楷体/特粗展示体等会自动切换。
TEXT_FONT_MATCH = _env_flag("TEXT_FONT_MATCH", True)
# 斜体检测增益门槛：最佳剪切的列对齐度必须比正体(shear=0)高出此比例才判定为斜体，
# 避免正体文字因字形/噪声出现伪峰被误判为斜体（正体伪峰增益通常 <1%）。
TEXT_ITALIC_GAIN = _env_float("TEXT_ITALIC_GAIN", 0.02)
# 译文字号上限：限制 fit 搜索的最大字号 ≤「原图文字像素高度 × 此系数」。
# 旧逻辑只约束单框，译文比原文短（字少）时会把字号撑满 OCR 框、远大于原文，导致
# 相邻行绘制区重叠（如 42.png 的「数量/有限」）或金额文字被异常放大（$49）。
# 1.0 = 译文不超过原文字像素高；设 TEXT_FONT_SIZE_CAP=0 关闭此限制。
TEXT_FONT_SIZE_CAP = _env_flag("TEXT_FONT_SIZE_CAP", True)
TEXT_FONT_SIZE_CAP_RATIO = _env_float("TEXT_FONT_SIZE_CAP_RATIO", 1.0)
# 译文整体旋转：跟随 OCR 4 点框的倾角（如 44.png 的 NEW 有 -21°）。设 0 关闭。
TEXT_ROTATION_ENABLE = _env_flag("TEXT_ROTATION_ENABLE", True)
TEXT_ROTATION_MIN_DEG = _env_float("TEXT_ROTATION_MIN_DEG", 1.5)
# 弧形文字：检测原图墨迹列质心是否呈弧线（偏离直线阈值 ARC_MIN_DEV 像素），
# 若是则把译文沿弧线逐字旋转贴合绘制（如 42.png 的「$90 VALUE」）。设 0 关闭。
ARC_TEXT_ENABLE = _env_flag("ARC_TEXT_ENABLE", True)
ARC_MIN_DEV = _env_float("ARC_MIN_DEV", 4.0)
ARC_MIN_SPAN = _env_float("ARC_MIN_SPAN", 60.0)
# 弧线必须是二次曲线的良好拟合：双线互相渗入（如 42 的 limited/stock 紧邻行）会让质心
# 在两个 y 层级跳变，二次拟合残差很大，据此排除假弧线。真圆弧（徽章文字）用抛物线近似
# 时残差约 10px，故阈值放到 12；污染/噪点的残差通常 >30，仍能排除。
ARC_MAX_RESID = _env_float("ARC_MAX_RESID", 12.0)
# 「保留原文」分类：命中的行不做 inpaint 擦除、不重绘译文，直接保留原图像素。
# 用途：① 金额/纯数字/符号无需翻译（如 42.png 的 $49）；② 商品本体文字（唇膏管身
# 印刷字）不应翻译（如 43/44.png）。判定维度：纯金额、竖排、重复出现、旋转小字。
# 设 PRESERVE_AMOUNT=0 关闭金额保留；PRESERVE_PRODUCT_TEXT=0 关闭商品本体判定。
PRESERVE_AMOUNT = _env_flag("PRESERVE_AMOUNT", True)
PRESERVE_PRODUCT_TEXT = _env_flag("PRESERVE_PRODUCT_TEXT", True)
_PURE_AMOUNT_RE = re.compile(r'^\s*[\$¥€£]?\s*\d{1,4}([.,]\d{1,2})?\s*$')
_PURE_INTEGER_RE = re.compile(r'^\s*\d{1,5}\s*$')


def is_pure_amount_or_number(text):
    """纯金额 / 纯整数 → 应保留原文不翻译（如 $49、$90、49）。"""
    t = (text or "").strip()
    if not t:
        return False
    return bool(_PURE_AMOUNT_RE.match(t) or _PURE_INTEGER_RE.match(t))


def _box_angle_deg(box):
    """OCR 4 点框顶边的旋转角（度），水平≈0。"""
    try:
        b = np.asarray(box, dtype=np.float32)
        if len(b) < 2:
            return 0.0
        return float(np.degrees(np.arctan2(b[1][1] - b[0][1], b[1][0] - b[0][0])))
    except Exception:
        return 0.0


def _aa_rect(box):
    b = np.asarray(box, dtype=np.float32)
    return [float(b[:, 0].min()), float(b[:, 1].min()),
            float(b[:, 0].max()), float(b[:, 1].max())]


def _rect_overlap(r1, r2):
    x0 = max(r1[0], r2[0]); y0 = max(r1[1], r2[1])
    x1 = min(r1[2], r2[2]); y1 = min(r1[3], r2[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def ocr_angle_for_box(layout_box, ocr_results):
    """找与 layout 轴对齐框重叠最大的原始 OCR 框，返回其顶边倾角（度）。
    layout 会把框归一化成轴对齐、丢失旋转角，需从原始 OCR 框恢复（如 44.png 的 NEW）。"""
    if not layout_box:
        return 0.0
    lr = _aa_rect(layout_box)
    la = max(1.0, (lr[2] - lr[0]) * (lr[3] - lr[1]))
    best = None; best_score = 0.0
    for r in ocr_results or []:
        ob = r.get("box")
        if not ob:
            continue
        orr = _aa_rect(ob)
        ov = _rect_overlap(lr, orr)
        if ov <= 0:
            continue
        oa = max(1.0, (orr[2] - orr[0]) * (orr[3] - orr[1]))
        score = ov / min(la, oa)
        if score > best_score:
            best_score = score
            best = ob
    if best is None or best_score < 0.3:
        return 0.0
    return _box_angle_deg(best)


def classify_preserved_lines(paragraphs):
    """判定哪些 layout 行应「保留原文」（跳过 inpaint 擦除 + 跳过译文绘制）。
    返回 set[(para_idx, line_idx)]。规则（任一命中即保留）：
      1. 纯金额 / 纯整数（PRESERVE_AMOUNT）
      2. 竖排文字：框高/宽 > 2 且文本≥2字（商品管身竖排印刷，PRESERVE_PRODUCT_TEXT）
      3. 重复文本：归一化后在≥2个不同位置出现（商品重复印刷，PRESERVE_PRODUCT_TEXT）
      4. 旋转小字：|倾角|>3° 且框宽<55 且面积<6000（商品管身斜印小字；海报大字如
         NEW 虽有倾角但框宽大，不会误判，PRESERVE_PRODUCT_TEXT）
    """
    preserve = set()
    norm_items = []  # (pi, li, norm_text, cx, cy, box_arr)
    for pi, para in enumerate(paragraphs or []):
        for li, line in enumerate(para or []):
            t = (line.get("text") or "").strip()
            if not t:
                continue
            try:
                b = np.asarray(line.get("box"), dtype=np.float32)
                if len(b) < 3:
                    continue
                cx, cy = float(b[:, 0].mean()), float(b[:, 1].mean())
            except Exception:
                continue
            nt = re.sub(r"\s+", "", t).upper()
            norm_items.append((pi, li, nt, cx, cy, b))
    # 重复判定：同一归一化文本出现在≥2个中心距>25px的位置
    groups = {}
    for it in norm_items:
        groups.setdefault(it[2], []).append(it)
    if PRESERVE_PRODUCT_TEXT:
        for nt, items in groups.items():
            if len(nt) < 2 or len(nt) > 14:
                continue  # 单字符噪点 / 过长标语不参与重复判定
            uniq = []
            for it in items:
                if all(abs(it[3] - u[3]) > 25 or abs(it[4] - u[4]) > 25 for u in uniq):
                    uniq.append(it)
            if len(uniq) >= 2:
                for it in items:
                    preserve.add((it[0], it[1]))
        # 模糊重复：OCR 常把商品上同一串文字读成略有出入的版本（如 COLOUR / OLOUR /
        # COLOURT）。允许子串/超串归组：A 含于 B 或 B 含于 A，长度比 ≥0.6，且在中心距
        # >25px 的不同位置出现，即视为同一商品重复印刷 → 保留原文。
        n = len(norm_items)
        for i in range(n):
            if (norm_items[i][0], norm_items[i][1]) in preserve:
                continue
            a = norm_items[i][2]
            if len(a) < 2 or len(a) > 10:
                continue
            found = None
            for j in range(n):
                if i == j:
                    continue
                b = norm_items[j][2]
                if len(b) < 2 or len(b) > 10 or a == b:
                    continue
                short, long_ = (a, b) if len(a) <= len(b) else (b, a)
                if short not in long_ or len(short) / len(long_) < 0.6:
                    continue
                if (abs(norm_items[i][3] - norm_items[j][3]) <= 25
                        and abs(norm_items[i][4] - norm_items[j][4]) <= 25):
                    continue  # 同一位置，不算重复
                found = j
                break
            if found is not None:
                preserve.add((norm_items[i][0], norm_items[i][1]))
                preserve.add((norm_items[found][0], norm_items[found][1]))
    for pi, li, nt, cx, cy, b in norm_items:
        t = paragraphs[pi][li].get("text", "")
        w = float(b[:, 0].max() - b[:, 0].min())
        h = float(b[:, 1].max() - b[:, 1].min())
        if PRESERVE_AMOUNT and is_pure_amount_or_number(t):
            preserve.add((pi, li))
            continue
        if not PRESERVE_PRODUCT_TEXT:
            continue
        tlen = len(t.strip())
        if w > 0 and h / w > 2.0 and tlen >= 2:  # 竖排
            preserve.add((pi, li))
            continue
        ang = abs(_box_angle_deg(b))
        if ang > 3.0 and w < 55.0 and (w * h) < 6000.0 and tlen >= 2:  # 旋转小字
            preserve.add((pi, li))
            continue
    return preserve


def merge_translations(merged_ocr_results, ocr_line_results):
    """
    Heuristically distribute merged translations back into OCR results.
    Geometry-aware: uses bounding box sizes to allocate translated text.
    Ensures no text loss through careful word distribution.
    """
    for entry in merged_ocr_results:
        group_ids = entry["group_indices"]
        translated_text = entry["merged_text"].strip()
        if not translated_text or not group_ids:
            continue

        # 1️⃣ Single OCR element → direct assignment
        if len(group_ids) == 1:
            ocr_line_results[group_ids[0]]["merged_text"] = translated_text
            continue

        # 2️⃣ Gather box geometry
        boxes = []
        for i in group_ids:
            poly = np.array(ocr_line_results[i].get("box", []))
            if len(poly) == 0:
                boxes.append((1, 1))  # Default size if no box
                continue
            x_min, y_min = poly[:, 0].min(), poly[:, 1].min()
            x_max, y_max = poly[:, 0].max(), poly[:, 1].max()
            boxes.append((x_max - x_min, y_max - y_min))  # (width, height)

        widths = np.array([w for w, _ in boxes])
        heights = np.array([h for _, h in boxes])

        # Determine orientation — horizontal vs vertical text line
        total_width = widths.sum()
        total_height = heights.sum()
        orientation = "vertical" if total_height > total_width * 1.5 else "horizontal"

        # 3️⃣ Word-level distribution
        trans_words = translated_text.split()
        total_words = len(trans_words)

        if total_words == 0:
            continue

        if total_words <= 1:
            # 🧠 One-word translation: assign to dominant (widest/tallest) box
            dominant_idx = (
                np.argmax(heights) if orientation == "vertical" else np.argmax(widths)
            )
            for j, gid in enumerate(group_ids):
                ocr_line_results[gid]["merged_text"] = (
                    translated_text if j == dominant_idx else ""
                )
            continue

        # 4️⃣ Multi-word translation: proportional allocation by geometry
        geom_sizes = heights if orientation == "vertical" else widths
        geom_sizes = np.maximum(geom_sizes, 1e-3)
        proportions = geom_sizes / geom_sizes.sum()

        # Calculate word counts per element
        num_elements = len(group_ids)
        word_counts = np.zeros(num_elements, dtype=int)

        # Distribute words proportionally
        for i in range(num_elements):
            word_counts[i] = max(1, int(proportions[i] * total_words))

        # Ensure all words are allocated (fix rounding errors)
        allocated = word_counts.sum()
        if allocated < total_words:
            # Distribute remaining words to elements with highest proportions
            remaining = total_words - allocated
            top_indices = np.argsort(proportions)[-remaining:]
            for idx in top_indices:
                word_counts[idx] += 1
        elif allocated > total_words:
            # Remove excess words from elements with lowest proportions
            excess = allocated - total_words
            for _ in range(excess):
                # Remove 1 word from the element with lowest proportion that has > 1 word
                for idx in np.argsort(proportions):
                    if word_counts[idx] > 1:
                        word_counts[idx] -= 1
                        break

        # 5️⃣ Assign words to OCR elements in order
        word_idx = 0
        for gid, count in zip(group_ids, word_counts):
            chunk = " ".join(trans_words[word_idx:word_idx + count])
            word_idx += count
            ocr_line_results[gid]["merged_text"] = chunk

    return ocr_line_results

def proportional_word_split(text: str, num_parts: int, proportions: np.ndarray) -> List[str]:
    """
    Split text into parts based on proportions, ensuring each part gets at least some text.
    """
    words = text.split()
    if not words:
        return [""] * num_parts

    if len(words) == 1:
        # Single word goes to the largest proportion
        result = [""] * num_parts
        result[np.argmax(proportions)] = text
        return result

    # Normalize proportions
    proportions = np.array(proportions, dtype=float)
    proportions = proportions / proportions.sum()

    # Calculate word counts per part (ensure at least 1 word per part if possible)
    total_words = len(words)
    word_counts = np.round(proportions * total_words).astype(int)

    # Ensure each part gets at least 1 word if we have enough words
    if total_words >= num_parts:
        word_counts = np.maximum(word_counts, 1)

    # Adjust to match total
    diff = total_words - word_counts.sum()
    if diff > 0:
        # Add remaining words to parts with highest proportions
        indices = np.argsort(proportions)[::-1]
        for i in range(diff):
            word_counts[indices[i % len(indices)]] += 1
    elif diff < 0:
        # Remove excess words from parts with lowest proportions
        indices = np.argsort(proportions)
        for i in range(abs(diff)):
            idx = indices[i % len(indices)]
            if word_counts[idx] > 1:
                word_counts[idx] -= 1

    # Split words according to counts
    result = []
    word_idx = 0
    for count in word_counts:
        if count > 0:
            result.append(" ".join(words[word_idx:word_idx + count]))
            word_idx += count
        else:
            result.append("")

    return result

def proportional_word_split(text: str, num_parts: int, proportions: np.ndarray) -> List[str]:
    """
    Split text into parts based on proportions, ensuring each part gets at least some text.
    """
    words = text.split()
    if not words:
        return [""] * num_parts

    if len(words) == 1:
        # Single word goes to the largest proportion
        result = [""] * num_parts
        result[np.argmax(proportions)] = text
        return result

    # Normalize proportions
    proportions = np.array(proportions, dtype=float)
    proportions = proportions / proportions.sum()

    # Calculate word counts per part (ensure at least 1 word per part if possible)
    total_words = len(words)
    word_counts = np.round(proportions * total_words).astype(int)

    # Ensure each part gets at least 1 word if we have enough words
    if total_words >= num_parts:
        word_counts = np.maximum(word_counts, 1)

    # Adjust to match total
    diff = total_words - word_counts.sum()
    if diff > 0:
        # Add remaining words to parts with highest proportions
        indices = np.argsort(proportions)[::-1]
        for i in range(diff):
            word_counts[indices[i % len(indices)]] += 1
    elif diff < 0:
        # Remove excess words from parts with lowest proportions
        indices = np.argsort(proportions)
        for i in range(abs(diff)):
            idx = indices[i % len(indices)]
            if word_counts[idx] > 1:
                word_counts[idx] -= 1

    # Split words according to counts
    result = []
    word_idx = 0
    for count in word_counts:
        if count > 0:
            result.append(" ".join(words[word_idx:word_idx + count]))
            word_idx += count
        else:
            result.append("")

    return result


def merge_translations_smart(merged_ocr_results: List[Dict], ocr_line_results: List[Dict]) -> List[Dict]:
    """
    Geometry-aware translation merger with word-level splitting.
    Properly handles line structure to prevent text concatenation.
    Marks lines that are part of merged groups so they can be drawn together.

    Args:
        merged_ocr_results: List of merged groups with translations
            [{"group_indices": [0, 1], "merged_text": "translated text"}, ...]
        ocr_line_results: List of OCR line results (modified in place)
            [{"text": "...", "box": [[x,y], ...], "merged_text": ""}, ...]
    """
    # Initialize all lines with empty merged_text and group info
    for line in ocr_line_results:
        line["merged_text"] = ""
        line["merge_group_id"] = None  # Track which merge group this belongs to
        line["is_primary_line"] = False  # Only primary line shows text

    for group_idx, entry in enumerate(merged_ocr_results):
        group_ids = entry.get("group_indices", [])
        merged_text = entry.get("merged_text", "").strip()
        # Phase 3: 整段候选（同组各行共享，渲染时按行框比例拆词）
        entry_cands = entry.get("candidates")

        if not group_ids:
            continue

        # Mark all lines in this group (+ 透传候选)
        for gid in group_ids:
            if gid < len(ocr_line_results):
                ocr_line_results[gid]["merge_group_id"] = group_idx
                if entry_cands:
                    ocr_line_results[gid]["merged_candidates"] = entry_cands

        # If no translation, use original text
        if not merged_text:
            for gid in group_ids:
                if gid < len(ocr_line_results):
                    ocr_line_results[gid]["merged_text"] = ocr_line_results[gid].get("text", "")
                    ocr_line_results[gid]["is_primary_line"] = True
            continue

        # Single line → direct assign
        if len(group_ids) == 1:
            gid = group_ids[0]
            if gid < len(ocr_line_results):
                ocr_line_results[gid]["merged_text"] = merged_text
                ocr_line_results[gid]["is_primary_line"] = True
            continue

        # Multi-line group → split based on geometry
        widths, heights = [], []
        for gid in group_ids:
            if gid >= len(ocr_line_results):
                widths.append(1)
                heights.append(1)
                continue

            box = np.array(ocr_line_results[gid].get("box", []))
            if len(box) == 0:
                widths.append(1)
                heights.append(1)
                continue

            x_min, y_min = box[:, 0].min(), box[:, 1].min()
            x_max, y_max = box[:, 0].max(), box[:, 1].max()
            widths.append(max(1, x_max - x_min))
            heights.append(max(1, y_max - y_min))

        widths = np.array(widths)
        heights = np.array(heights)

        # Determine orientation
        orientation = "vertical" if heights.sum() > widths.sum() * 1.5 else "horizontal"
        proportions = heights if orientation == "vertical" else widths

        # Split text proportionally
        split_texts = proportional_word_split(merged_text, len(group_ids), proportions)

        # Assign to OCR lines and mark primary
        for idx, (gid, part) in enumerate(zip(group_ids, split_texts)):
            if gid < len(ocr_line_results):
                ocr_line_results[gid]["merged_text"] = part.strip()
                ocr_line_results[gid]["is_primary_line"] = True  # All split parts are primary

    return ocr_line_results


def extract_text_color_from_diff(poly, orig_cv, inpaint_cv):
    """Extract text color by comparing original and inpainted regions."""
    def ensure_3ch_uint8(img):
        if img is None:
            raise ValueError("Image is None")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img.astype(np.uint8)

    orig_cv = ensure_3ch_uint8(orig_cv)
    inpaint_cv = ensure_3ch_uint8(inpaint_cv)

    if orig_cv.shape[:2] != inpaint_cv.shape[:2]:
        inpaint_cv = cv2.resize(inpaint_cv, (orig_cv.shape[1], orig_cv.shape[0]))

    mask = np.zeros(orig_cv.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 255)

    orig_region = cv2.bitwise_and(orig_cv, orig_cv, mask=mask)
    inpaint_region = cv2.bitwise_and(inpaint_cv, inpaint_cv, mask=mask)

    diff = cv2.absdiff(orig_region, inpaint_region)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, text_mask = cv2.threshold(diff_gray, 25, 255, cv2.THRESH_BINARY)

    text_pixels = orig_region[text_mask == 255].reshape(-1, 3)

    if len(text_pixels) < 10:
        # Fallback: invert background
        mean_bg = np.mean(inpaint_region[mask == 255].reshape(-1, 3), axis=0)
        color_rgb = 255 - mean_bg[::-1]
        return tuple(int(c) for c in np.clip(color_rgb, 0, 255))

    med_bgr = np.median(text_pixels, axis=0)
    color_rgb = med_bgr[::-1]

    bright = np.mean(color_rgb)
    if bright < 80:
        color_rgb[:] = 0
    if bright > 200:
        color_rgb[:] = 255

    return tuple(int(c) for c in np.clip(color_rgb, 0, 255))


def _clamp_color(color_rgb):
    """极暗→纯黑、极亮→纯白，与旧取色逻辑保持一致的钳制。"""
    c = np.array(color_rgb, dtype=float)
    bright = float(np.mean(c))
    if bright < 80:
        c[:] = 0
    elif bright > 200:
        c[:] = 255
    return tuple(int(v) for v in np.clip(c, 0, 255))


def _build_stroke_mask(orig_cv, y0, x0, y1, x1, text_color_bgr):
    """从原图干净二值化得到含抗锯齿边缘的真实笔画掩膜（Otsu 自适应阈值 + 按文字色选极性）。
    kmeans 文字簇只取笔画核心、丢掉边缘，会把字重低估近一半；此掩膜用于字重/斜体/字体匹配更准。
    返回与 (y0..y1, x0..x1) 同尺寸的 uint8 掩膜（255=笔画），失败返回 None。"""
    if text_color_bgr is None:
        return None
    crop = orig_cv[y0:y1 + 1, x0:x1 + 1]
    if crop is None or crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Otsu 两种极性（亮为前景 / 暗为前景），选前景平均色更接近文字色的那个，
    # 自动适配白字深底 / 深字浅底，并保留抗锯齿边缘（Otsu 含灰边）。
    _, m_bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, m_dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    tc = np.array(text_color_bgr, np.float32)

    def _fg_dist(m):
        p = crop[m > 0]
        if len(p) == 0:
            return float("inf")
        return float(np.linalg.norm(p.mean(axis=0) - tc))

    return m_bright if _fg_dist(m_bright) <= _fg_dist(m_dark) else m_dark


def extract_text_style_from_diff(poly, orig_cv, inpaint_cv, text=""):
    """在 extract_text_color_from_diff 基础上，把差分像素聚类成「文字色」和「阴影色」。

    返回 dict:
      text_color:   (r,g,b) 文字主色（已分离阴影像素，不再被阴影污染）
      has_shadow:   是否检测到投影阴影
      shadow_color: (r,g,b) 阴影颜色（无阴影时 None）
      shadow_offset:(dx,dy)  阴影相对文字的像素偏移（无阴影时 None）
      shadow_blur:  float    阴影高斯模糊半径估算（无阴影时 None）
    """
    def ensure_3ch(img):
        if img is None:
            raise ValueError("Image is None")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img.astype(np.uint8)

    orig_cv = ensure_3ch(orig_cv)
    inpaint_cv = ensure_3ch(inpaint_cv)
    if orig_cv.shape[:2] != inpaint_cv.shape[:2]:
        inpaint_cv = cv2.resize(inpaint_cv, (orig_cv.shape[1], orig_cv.shape[0]))

    mask = np.zeros(orig_cv.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(poly, dtype=np.int32)], 255)
    orig_region = cv2.bitwise_and(orig_cv, orig_cv, mask=mask)
    inpaint_region = cv2.bitwise_and(inpaint_cv, inpaint_cv, mask=mask)

    diff = cv2.absdiff(orig_region, inpaint_region)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, text_mask = cv2.threshold(diff_gray, 25, 255, cv2.THRESH_BINARY)

    bg_pixels = inpaint_region[mask == 255].reshape(-1, 3)
    bg_mean = (np.mean(bg_pixels, axis=0) if len(bg_pixels)
               else np.array([128.0, 128.0, 128.0]))

    ys, xs = np.where(text_mask == 255)
    text_pixels = orig_cv[ys, xs].reshape(-1, 3)
    result = {"text_color": None, "has_shadow": False, "shadow_color": None,
              "shadow_offset": None, "shadow_blur": None,
              "text_weight": "regular", "text_weight_ratio": 0.0,
              "text_weight_tier": "regular", "text_slant": 0.0,
              "text_font_path": None, "ink_x0": None, "ink_x1": None,
              "ink_y0": None, "ink_y1": None, "ink_cap_h": None,
              "ink_col_centroids": None}

    if len(text_pixels) < 10:
        color_rgb = 255 - bg_mean[::-1]
        result["text_color"] = tuple(int(c) for c in np.clip(color_rgb, 0, 255))
        return result

    # 聚类成 2 类：文字主体 vs 阴影（cv2.kmeans，无 sklearn 依赖）
    try:
        data = np.float32(text_pixels)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(data, 2, None, criteria, 3,
                                        cv2.KMEANS_PP_CENTERS)
    except Exception:
        result["text_color"] = _clamp_color(np.median(text_pixels, axis=0)[::-1])
        return result
    labels = labels.flatten()
    c0, c1 = centers[0], centers[1]
    n0 = int(np.sum(labels == 0)); n1 = int(np.sum(labels == 1))
    inter = float(np.linalg.norm(c0 - c1))  # 两类色心距离

    # 文字类 = 离背景更远 + 更亮的那一类（阴影通常更暗、更贴近背景亮度）
    def score(c):
        return float(np.linalg.norm(c - bg_mean)) * 0.6 + float(np.mean(c)) * 0.4
    text_lbl = 0 if score(c0) >= score(c1) else 1
    shad_lbl = 1 - text_lbl

    text_px = text_pixels[labels == text_lbl]
    text_color_bgr = np.median(text_px, axis=0)
    result["text_color"] = _clamp_color(text_color_bgr[::-1])

    # 用「纯文字簇」掩膜估字重与斜体（排除阴影像素，避免阴影膨胀笔画、扭曲斜度）。
    t_ys_all, t_xs_all = ys[labels == text_lbl], xs[labels == text_lbl]
    if len(t_ys_all) >= 10:
        y0t, y1t = int(t_ys_all.min()), int(t_ys_all.max())
        x0t, x1t = int(t_xs_all.min()), int(t_xs_all.max())
        text_only = np.zeros((y1t - y0t + 1, x1t - x0t + 1), np.uint8)
        text_only[t_ys_all - y0t, t_xs_all - x0t] = 255
        cap_h = y1t - y0t + 1
        # 原文字像素高度（绝对图像坐标 y 范围），用于给译文字号设上限，避免译文被放大。
        result["ink_y0"] = y0t
        result["ink_y1"] = y1t
        result["ink_cap_h"] = cap_h
        # 弧形基线检测：每列墨迹质心 y + 像素数（绝对图像坐标），渲染时拟合弧线并沿弧绘制。
        _col_cents = []
        _xmin_c = int(t_xs_all.min())
        _xmax_c = int(t_xs_all.max())
        for _xc in range(_xmin_c, _xmax_c + 1):
            _msk = t_xs_all == _xc
            if _msk.any():
                _col_cents.append((_xc, float(t_ys_all[_msk].mean()), int(_msk.sum())))
        result["ink_col_centroids"] = _col_cents
        # 字重/斜体/字体匹配优先用原图干净笔画掩膜（含抗锯齿边缘，字重不会被低估）；
        # 颜色距离失败时回退到 kmeans 核心掩膜。
        stroke_mask = _build_stroke_mask(orig_cv, y0t, x0t, y1t, x1t, text_color_bgr)
        metric_mask = stroke_mask
        if metric_mask is None or int((metric_mask > 0).sum()) < 20:
            metric_mask = text_only
        # 墨迹实际左右边界（绝对图像坐标），用于按原图文字真实位置判对齐
        # （OCR 框常是整行宽矩形，不反映文字是左/右/居中；用墨迹边界才准）。
        _my, _mx = np.where(metric_mask > 0)
        if len(_mx) > 0:
            result["ink_x0"] = int(_mx.min()) + x0t
            result["ink_x1"] = int(_mx.max()) + x0t
        # 弧形基线质心：优先用「按文字色过滤的笔画掩膜」(stroke_mask) 重算——
        # OCR 框偏大时（如 42 的徽章把整圈金环包进来），kmeans 差分会被背景污染，
        # 导致弧线要么被 qres 拒掉、要么拟合到错误的背景弧。笔画掩膜只留文字色像素，干净。
        _arc_mask = stroke_mask
        if _arc_mask is None or int((_arc_mask > 0).sum()) < 20:
            _arc_mask = metric_mask
        if _arc_mask is not None and int((_arc_mask > 0).sum()) >= 20:
            _clean_cents = []
            _ah, _aw = _arc_mask.shape
            for _cc in range(_aw):
                _col = _arc_mask[:, _cc]
                _nz = np.where(_col > 0)[0]
                if len(_nz) > 0:
                    _clean_cents.append((x0t + _cc, float(_nz.mean()) + y0t, int(len(_nz))))
            if len(_clean_cents) >= 4:
                result["ink_col_centroids"] = _clean_cents
                # 同步更新墨迹 y 带，避免译文垂直容器仍用被污染的 kmeans 范围。
                _ays = np.concatenate([np.where(_arc_mask[:, _c] > 0)[0] for _c in range(_aw)
                                       if (_arc_mask[:, _c] > 0).any()]) if _aw else np.array([])
                if len(_ays) > 0:
                    result["ink_y0"] = int(_ays.min()) + y0t
                    result["ink_y1"] = int(_ays.max()) + y0t
        w = _estimate_text_weight(metric_mask, cap_h)
        result["text_weight"] = w["label"]
        result["text_weight_ratio"] = w["ratio"]
        result["text_weight_tier"] = w["tier"]
        result["text_slant"] = _estimate_slant(metric_mask)
        result["text_font_path"] = _match_font_family(text, metric_mask)

    total = n0 + n1
    shad_n = n1 if text_lbl == 0 else n0
    shad_c = c1 if text_lbl == 0 else c0
    text_c = c0 if text_lbl == 0 else c1
    frac = shad_n / total if total else 0.0

    # 候选条件（两类颜色明显不同 + 占比合理 + 阴影比文字暗 + 样本量足够）。
    candidate = (
        inter > 50 and            # 两类颜色明显不同（排除抗锯齿边缘）
        0.12 <= frac <= 0.85 and  # 阴影占比合理（不是零星噪点、也不是主体）
        float(np.mean(shad_c)) < float(np.mean(text_c)) - 15 and  # 阴影比文字暗
        shad_n >= 15 and len(text_px) >= 10
    )
    # 深色门控：真投影/描边是深色（黑/深灰，亮度≈0）；亮色"阴影"其实是文字自身的
    # 抗锯齿边缘或金属渐变（高光白 + 字身金），是假阳性。
    shad_lum = (0.114 * float(shad_c[0]) + 0.587 * float(shad_c[1])
                + 0.299 * float(shad_c[2]))
    shadow_is_dark = shad_lum < TEXT_SHADOW_MAX_LUM
    has_sh = candidate and shadow_is_dark
    if os.environ.get("TEXT_STYLE_DEBUG"):
        result["shadow_lum"] = round(shad_lum, 1)
        result["shadow_dark"] = shadow_is_dark
    # 渐变/边缘假阳性：第二簇是文字本身而非阴影 → 合并两簇取真实文字色
    # （金属渐变文字拿到金/主色，而不是只取高光白；抗锯齿白字仍是白）。
    if candidate and not shadow_is_dark:
        result["text_color"] = _clamp_color(np.median(text_pixels, axis=0)[::-1])
    if has_sh:
        shad_px = text_pixels[labels == shad_lbl]
        result["shadow_color"] = tuple(
            int(v) for v in np.clip(np.median(shad_px, axis=0)[::-1], 0, 255))
        # 阴影偏移估计：在差分掩膜上构建 text/shadow 二值图，先删除「纯阴影行/列」
        # ——inpaint 常把框内背景也重绘，形成与文字不连通的暗带，会严重污染质心。
        # 删掉文字数为 0 的行/列里的阴影后，再用质心差估计偏移（鲁棒）。
        t_ys, t_xs = ys[labels == text_lbl], xs[labels == text_lbl]
        s_ys, s_xs = ys[labels == shad_lbl], xs[labels == shad_lbl]
        y0o, y1o = int(ys.min()), int(ys.max())
        x0o, x1o = int(xs.min()), int(xs.max())
        mh, mw = y1o - y0o + 1, x1o - x0o + 1
        Tm = np.zeros((mh, mw), np.uint8); Tm[t_ys - y0o, t_xs - x0o] = 1
        Sm = np.zeros((mh, mw), np.uint8); Sm[s_ys - y0o, s_xs - x0o] = 1
        Sm[Tm.sum(axis=1) == 0, :] = 0   # 去背景横带
        Sm[:, Tm.sum(axis=0) == 0] = 0   # 去背景纵带
        kept_ys, kept_xs = np.where(Sm > 0)
        if len(kept_ys) >= 5:
            dx = float((kept_xs.mean() + x0o) - t_xs.mean())
            dy = float((kept_ys.mean() + y0o) - t_ys.mean())
        else:
            # 退化：阴影全在条带里（少见），退回原始质心差
            dx = float(s_xs.mean() - t_xs.mean())
            dy = float(s_ys.mean() - t_ys.mean())
        # 空间一致性校验：真阴影是文字平移后的副本，把文字掩膜按偏移平移后
        # 应与阴影高度重叠；重叠率太低说明第二簇只是抗锯齿/背景噪点（假阳性）。
        idx, idy = int(round(dx)), int(round(dy))
        pad = 20
        Tp = np.zeros((mh + 2 * pad, mw + 2 * pad), np.uint8)
        Tp[pad:pad + mh, pad:pad + mw] = Tm
        Sp = np.zeros_like(Tp); Sp[pad:pad + mh, pad:pad + mw] = Sm
        Tshift = np.roll(Tp, (idy, idx), axis=(0, 1))
        overlap = int(np.logical_and(Tshift > 0, Sp > 0).sum())
        cov_t = overlap / max(int(Tm.sum()), 1)
        cov_s = overlap / max(int(Sm.sum()), 1)
        result["shadow_cov"] = (round(cov_t, 3), round(cov_s, 3))
        coherent = cov_t >= 0.06 and cov_s >= 0.20
        mag = (dx * dx + dy * dy) ** 0.5

        # 阴影厚度：阴影像素到最近文字像素的距离 p90（描边细、方向阴影可延伸）
        dist = cv2.distanceTransform((1 - Tm).astype(np.uint8), cv2.DIST_L2, 3)
        sd = dist[Sm > 0]
        thickness = float(np.percentile(sd, 90)) if len(sd) else 0.0
        result["shadow_thickness"] = round(thickness, 2)

        # 暴力搜索 [-R,R]：文字平移后与阴影的重叠场。
        #   peak_ratio 高=有明确方向峰（方向投影阴影）；低=平坦（对称描边）。
        #   best-overlap offset 作为质心偏移被 inpaint 背景条带污染时的稳健回退。
        R = 10
        Tbig = np.zeros((mh + 2 * R, mw + 2 * R), np.uint8)
        Tbig[R:R + mh, R:R + mw] = Tm
        Sbig = np.zeros_like(Tbig); Sbig[R:R + mh, R:R + mw] = Sm
        best_ov = -1; bfo_dx, bfo_dy = 0, 0
        sum_ov = 0; cnt = 0
        for ddy in range(-R, R + 1):
            for ddx in range(-R, R + 1):
                Ts = np.roll(Tbig, (ddy, ddx), axis=(0, 1))
                ov = int(np.logical_and(Ts > 0, Sbig > 0).sum())
                sum_ov += ov; cnt += 1
                if ov > best_ov:
                    best_ov = ov; bfo_dx, bfo_dy = ddx, ddy
        mean_ov = sum_ov / cnt if cnt else 1.0
        peak_ratio = best_ov / max(mean_ov, 1.0)
        result["shadow_peak"] = round(peak_ratio, 3)

        # 分类：peak_ratio>=1.50 → 方向投影阴影；否则 → 对称描边（居中）阴影。
        # 标定集（16 框）上 1.43(描边) 与 1.56(方向) 之间无重叠，阈值 1.50 零错误。
        is_directional = peak_ratio >= 1.50
        centroid_mag = mag  # 留作描边门控（stroke 分支会把 mag 清零）
        if is_directional:
            result["shadow_mode"] = "directional"
            # 质心偏移远大于阴影厚度 → 被背景条带污染，回退到最佳重叠偏移。
            # 仅对厚度≥2px 的真阴影回退，避免扰动薄的疑似假阳性（渐变背景渗色）。
            if thickness >= 2.0 and mag > 3.0 * thickness:
                dx, dy = float(bfo_dx), float(bfo_dy)
                mag = (dx * dx + dy * dy) ** 0.5
            if mag > 14:  # 限制最大偏移，避免异常估计
                s = 14.0 / mag; dx *= s; dy *= s
            use_offset = mag >= 1.0
        else:
            result["shadow_mode"] = "stroke"
            result["shadow_stroke_width"] = int(max(2, min(5, round(thickness))))
            dx, dy, mag = 0.0, 0.0, 0.0
            use_offset = False

        # 通过条件：方向阴影需「质心偏移处重叠一致」；描边是居中的，重叠率天然
        # 偏低，改用「厚度≤8 且质心偏移小(<5px，确为居中)」放行，避免漏画真描边。
        stroke_ok = (result["shadow_mode"] == "stroke"
                     and thickness <= 8.0 and centroid_mag < 5.0)
        if (coherent and (use_offset or result["shadow_mode"] == "stroke")) or stroke_ok:
            result["shadow_offset"] = (dx, dy)
            # 模糊自动估算：阴影差分大部分 >60 → 硬阴影 blur=0，否则软阴影≈1.5
            shad_diff = diff_gray[s_ys, s_xs]
            hard_frac = float(np.mean(shad_diff > 60)) if len(shad_diff) else 0.0
            result["shadow_blur"] = 0.0 if hard_frac > 0.7 else 1.5
            result["has_shadow"] = True
    return result


_FONT_PATH_CACHE = {"path": None, "checked": False}


def _get_font_path():
    """解析一个可缩放且含 CJK 字形的字体（跨平台）。

    原代码硬编码 Linux 路径 /usr/share/.../DejaVuSans.ttf，在 Windows 上不存在，
    会回退到 ImageFont.load_default()——那是固定尺寸位图字体：字号参数被忽略
    （译文永远极小）且不含中文字形（EN→zh 渲染成豆腐块）。这里优先选系统中文字体。
    可用环境变量 TRANSLATE_FONT_PATH 覆盖。
    """
    if _FONT_PATH_CACHE["checked"]:
        return _FONT_PATH_CACHE["path"]
    _FONT_PATH_CACHE["checked"] = True
    candidates = [
        os.getenv("TRANSLATE_FONT_PATH", ""),
        r"C:\Windows\Fonts\msyh.ttc",        # Microsoft YaHei（CJK + Latin）
        r"C:\Windows\Fonts\msyhbd.ttc",      # Microsoft YaHei Bold
        r"C:\Windows\Fonts\simhei.ttf",      # 黑体（CJK）
        r"C:\Windows\Fonts\simsun.ttc",      # 宋体（CJK）
        r"C:\Windows\Fonts\Deng.ttf",        # 等线（CJK）
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for cand in candidates:
        if not cand or not os.path.isfile(cand):
            continue
        try:
            ImageFont.truetype(cand, 12)
            _FONT_PATH_CACHE["path"] = cand
            return cand
        except Exception:
            continue
    return None


_BOLD_FONT_PATH_CACHE = {"path": None, "checked": False, "fallback": False}


def _get_bold_font_path():
    """解析粗体字体（优先与常规体同族的粗体），找不到则回退到常规体路径。"""
    if _BOLD_FONT_PATH_CACHE["checked"]:
        return _BOLD_FONT_PATH_CACHE["path"]
    _BOLD_FONT_PATH_CACHE["checked"] = True
    candidates = [
        os.getenv("TRANSLATE_BOLD_FONT_PATH", ""),
        r"C:\Windows\Fonts\msyhbd.ttc",      # Microsoft YaHei Bold
        r"C:\Windows\Fonts\simhei.ttf",      # 黑体（粗）
        r"C:\Windows\Fonts\Dengb.ttf",       # 等线粗体
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    ]
    for cand in candidates:
        if not cand or not os.path.isfile(cand):
            continue
        try:
            ImageFont.truetype(cand, 12)
            _BOLD_FONT_PATH_CACHE["path"] = cand
            return cand
        except Exception:
            continue
    # 回退到常规体（至少保证有字可画）
    fallback = _get_font_path()
    _BOLD_FONT_PATH_CACHE["path"] = fallback
    return fallback


# CJK 统一表意 + 假名 + 韩文 + 全角标点：这些字符按「字」折行，不留空格
_CJK_RE = re.compile(
    r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
    r"\uf900-\ufaff\uac00-\ud7af]"
)


def _existing_font(path):
    """字体文件存在且可加载则返回路径，否则 None。"""
    if not path or not os.path.isfile(path):
        return None
    try:
        ImageFont.truetype(path, 12)
        return path
    except Exception:
        return None


# 特粗/黑级（Heavy/Black）输出字体：原图是特粗展示体时，译文用同级粗体渲染。
# 拉丁用 Arial Black（系统自带的黑重无衬线，干净不发糊）；CJK 用黑体（simhei）。
# 找不到则回退到合成匹配的字体，保证始终有字可画。
_HEAVY_LATIN_FONT = _existing_font(r"C:\Windows\Fonts\ariblk.ttf")
_HEAVY_CJK_FONT = _existing_font(r"C:\Windows\Fonts\simhei.ttf")
# CJK→Latin 粗体匹配字体：原图是 CJK 粗体（如微软雅黑粗体，无衬线 700）时，
# 译文拉丁用 Arial Bold（无衬线 700，与原图同字重级、风格接近）。
# 不用 ariblk（Arial Black 900）——字重过重、几何感强，与原图差异大（用户反馈）。
_LATIN_BOLD_FONT = _existing_font(r"C:\Windows\Fonts\arialbd.ttf")


def _dominant_script(text):
    """判定文本主脚本：'cjk'（CJK 字符多于拉丁字母）否则 'latn'。
    选特粗字体时用：ariblk 无 CJK 字形，CJK 输出必须用 simhei，反之亦然。"""
    if not text:
        return "latn"
    n_latin = sum(1 for ch in text if "a" <= ch.lower() <= "z")
    n_cjk = len(_CJK_RE.findall(text))
    return "cjk" if n_cjk > n_latin else "latn"


_FONT_GLYPH_CACHE = {}


def _font_missing_chars(font_path, text):
    """检测 text 中 font_path 缺字形的字符（渲染与 .notdef 豆腐块完全相同→缺失）。
    选 ariblk/simhei 等特粗字体前调用：若有缺字则回退到匹配字体，避免出现 □。"""
    if not font_path or not text:
        return set()
    chars = tuple(sorted(set(text)))
    key = (font_path, chars)
    cached = _FONT_GLYPH_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        f = ImageFont.truetype(font_path, 40)
    except Exception:
        _FONT_GLYPH_CACHE[key] = set(chars)
        return set(chars)

    def _render(ch):
        im = Image.new("L", (64, 64), 0)
        ImageDraw.Draw(im).text((2, 2), ch, font=f, fill=255)
        return im.tobytes()

    notdef = _render("\uffff")  # U+FFFF 非字符，一定走 .notdef
    missing = {ch for ch in chars if _render(ch) == notdef}
    _FONT_GLYPH_CACHE[key] = missing
    return missing


# 短语分隔符：token 化时独立成 token，拼行时前后强制留空格（参照设计稿 "A · B"）
_SEP_JOINER_TOKENS = {"\u00b7", "\u2022", "\u30fb"}  # · • ・


def _is_word_token(tok):
    """token 是否算「西文词」（与前后词之间需留空格）。含 ASCII 字母/数字即是。"""
    return bool(re.search(r"[A-Za-z0-9]", tok))


def _tokenize_text(text):
    """切 token：每个 CJK 字一个 token；连续非空白非 CJK 字符算一个词；
    短语分隔圆点（· • ・）独立成 token，保证拼行时前后留空格。"""
    tokens = []
    buf = ""
    for ch in text:
        if ch.isspace():
            if buf:
                tokens.append(buf)
                buf = ""
        elif _CJK_RE.match(ch):
            if buf:
                tokens.append(buf)
                buf = ""
            tokens.append(ch)
        elif ch in _SEP_JOINER_TOKENS:
            if buf:
                tokens.append(buf)
                buf = ""
            tokens.append(ch)
        else:
            buf += ch
    if buf:
        tokens.append(buf)
    return tokens


def _join_line_tokens(tokens):
    """把同行 token 拼成字符串：西文词之间留空格，CJK 与其它之间不留；
    短语分隔圆点（· • ・）前后强制留空格。"""
    out = ""
    for i, t in enumerate(tokens):
        if i == 0:
            out = t
        else:
            prev = tokens[i - 1]
            need_space = (
                (prev in _SEP_JOINER_TOKENS or t in _SEP_JOINER_TOKENS)
                or (_is_word_token(prev) and _is_word_token(t))
            )
            out += (" " + t) if need_space else t
    return out


def wrap_text(draw, text, font, max_width):
    """贪心折行：CJK 按字、西文按词（不拆词），每行宽度 ≤ max_width。

    若某单词本身就宽于 max_width（极端长词），它单独成行并允许略微超宽，
    由上游字号搜索进一步缩小字号消化，避免死循环。
    """
    if max_width <= 0:
        return [text]
    tokens = _tokenize_text(text.replace("\n", " "))
    if not tokens:
        return [""]
    lines = []
    cur = []
    for tok in tokens:
        trial = _join_line_tokens(cur + [tok])
        if draw.textlength(trial, font=font) <= max_width or not cur:
            cur.append(tok)
        else:
            lines.append(_join_line_tokens(cur))
            cur = [tok]
    if cur:
        lines.append(_join_line_tokens(cur))
    return lines


def _text_line_height(draw, font):
    bbox = draw.textbbox((0, 0), "Ayg", font=font)
    return max(1, int(bbox[3] - bbox[1]))


def fit_wrapped_font(draw, text, font_path, max_width, max_height,
                     font_min=8, line_spacing=1.2, wrap=True,
                     max_font_size=None):
    """在 max_width × max_height 区域内搜索能折行放下 text 的最大字号。

    返回 (font_size, lines, font)。从大字号往小试：每个字号先折行（宽度约束），
    再检查折行总高度 ≤ max_height，第一个满足的即最大可行字号。这样长译文会
    折成多行、字号只在高度不够时才下降，避免旧逻辑「单行塞不下就一路缩到 8px」
    导致文字 tiny 且偏离原图设计。
    max_font_size 给定时，搜索起点不超过该值（用于限制译文不超过原文字号）。
    """
    def _load(size):
        try:
            return (ImageFont.truetype(font_path, size)
                    if font_path else ImageFont.load_default())
        except Exception:
            return ImageFont.load_default()

    if max_width <= 0 or max_height <= 0 or not text:
        return font_min, [text], _load(font_min)

    start = max(int(max_height * 1.1), font_min + 1)
    start = min(start, 240)
    if max_font_size is not None and int(max_font_size) > font_min:
        start = min(start, int(max_font_size))
    for size in range(start, font_min - 1, -1):
        font = _load(size)
        lines = wrap_text(draw, text, font, max_width) if wrap else [text]
        lh = _text_line_height(draw, font)
        widest = max((draw.textlength(ln, font=font) for ln in lines), default=0)
        # 宽度（含超长词的单行情况）与折行总高度都必须落在区域内
        if widest <= max_width and lh * line_spacing * len(lines) <= max_height:
            return size, lines, font
    # 退化：最小字号也放不下时，仍返回最小字号 + 折行结果（允许少量溢出，优于空白）
    font = _load(font_min)
    return font_min, wrap_text(draw, text, font, max_width), font


def _classify_alignment(gap_left, gap_right, span):
    """根据行左/右边缘相对容器的留白判定水平对齐。

    修复旧逻辑：当一行恰好是段落里最宽的（同时贴左又贴右），旧的「gap_left<gap_right」
    会因两者都≈0 而误判为居中。新规则：左边缘贴近容器左 → 左对齐；右边缘贴近 → 右对齐；
    两侧都不贴近（居中留白）→ 居中。span 为容器宽度，tol 取 10px 或 5% 宽，取较大值。
    """
    tol = max(10.0, 0.05 * span) if span and span > 0 else 10.0
    if gap_left <= tol:
        return "left"
    if gap_right <= tol:
        return "right"
    return "center"


def _alignment_from_ink(box_ink_pairs):
    """按原图「文字墨迹的真实左右位置」判水平对齐，左/右/居中都跟随原图，不强制左对齐。
    box_ink_pairs: [(box, (ink_x0, ink_x1)|None), ...]，box 为 OCR 多边形（用于回退）。
    优先用墨迹边界：≥2 行有效时取它们公共左右边界当容器（识别段落列对齐）；
    仅 1 行时容器取该行 OCR 框；都无墨迹时回退到 OCR 框边缘。"""
    boxes = []
    inks = []
    for b, ink in box_ink_pairs:
        if b is None:
            continue
        boxes.append(np.asarray(b, dtype=np.float32))
        inks.append(ink)
    valid = []
    for ink in inks:
        if not ink:
            continue
        x0, x1 = ink
        if x0 is None or x1 is None:
            continue
        valid.append((float(x0), float(x1)))
    if len(valid) >= 2:
        # 用「多行相对几何」判对齐，而不是「墨迹在公共容器里的留白」——后者对紧贴
        # 文字的 OCR 框失效：最宽那行填满容器，左右留白都≈0，会被默认判成左对齐，
        # 而原图明明是居中（如 2.png 的 NEW ARRIVAL / Spring Collection 2026）。
        # 相对几何：各行是否共享同一条中心轴 / 左边缘 / 右边缘，松框紧框都适用。
        centers = [(x0 + x1) / 2.0 for x0, x1 in valid]
        lefts = [x0 for x0, _ in valid]
        rights = [x1 for _, x1 in valid]
        widths = [x1 - x0 for x0, x1 in valid]
        avg_w = float(np.mean(widths)) if widths else 0.0
        tol = max(8.0, 0.03 * avg_w) if avg_w > 0 else 8.0
        c_spread = max(centers) - min(centers)
        l_spread = max(lefts) - min(lefts)
        r_spread = max(rights) - min(rights)
        if c_spread <= tol:
            return "center"
        if l_spread <= tol:
            return "left"
        if r_spread <= tol:
            return "right"
        # 都不明显（罕见）：回退到容器留白法
        c_l, c_r = min(lefts), max(rights)
        avg_gl = float(np.mean([x0 - c_l for x0 in lefts]))
        avg_gr = float(np.mean([c_r - x1 for x1 in rights]))
        return _classify_alignment(avg_gl, avg_gr, c_r - c_l)
    if len(valid) == 1 and boxes:
        x0, x1 = valid[0]
        b = boxes[0]
        bl, br = float(b[:, 0].min()), float(b[:, 0].max())
        gl, gr, bw = x0 - bl, br - x1, br - bl
        # 墨迹几乎填满 OCR 框（留白总和 < 20% 框宽）时，框不提供可靠对齐信号——
        # OCR 框未必精确居中于文字，几像素不对称会被误判成左/右（如 20.png 的 NOA：
        # 左留白 11 / 右留白 5 被判成 right，实际原图居中）。此时视觉上左/右/中差异
        # 极小，默认居中最稳妥。
        if bw > 0 and (gl + gr) < 0.20 * bw:
            return "center"
        return _classify_alignment(gl, gr, bw)
    if boxes:
        c_l = min(b[:, 0].min() for b in boxes)
        c_r = max(b[:, 0].max() for b in boxes)
        avg_gl = float(np.mean([b[:, 0].min() - c_l for b in boxes]))
        avg_gr = float(np.mean([c_r - b[:, 0].max() for b in boxes]))
        return _classify_alignment(avg_gl, avg_gr, c_r - c_l)
    return "left"


def _estimate_text_weight(text_mask, cap_height):
    """从文字二值图估笔画粗细，返回 dict {label, ratio, tier}。

    label: 'bold' / 'regular'（兼容旧字段）；ratio: 笔画宽 / 字高；
    tier:  'regular' | 'bold' | 'heavy' | 'black'（字重分级，供选特粗字体）。
    text_mask: uint8，255=文字(尽量只含文字主体，不含阴影)；cap_height≈文字区域高度。
    用距离变换 p90 估半笔画宽（中位数≈w/4 会把字重低估近一半；p90≈笔画中心 w/2），
    maskSize=5 取更精确的浮点距离，双倍得笔画宽，再与字高比。
    """
    empty = {"label": "regular", "ratio": 0.0, "tier": "regular"}
    if text_mask is None:
        return empty
    fg = (text_mask > 0).astype(np.uint8)
    if int(fg.sum()) < 20:
        return empty
    # 估算单行帽高 = 最长的连续前景行带高度。合并多行的 OCR 框含行间距，
    # 若用整框高度当分母会把字重比算低近一半（标题误判为常规体）。
    row_fg = fg.sum(axis=1)
    cap_h = 0
    cur = 0
    for v in (row_fg > 0):
        cur = cur + 1 if v else 0
        if cur > cap_h:
            cap_h = cur
    if cap_h < 4:
        cap_h = max(1, int(cap_height) if cap_height else fg.shape[0])
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    vals = dist[fg > 0]
    if len(vals) == 0:
        return empty
    half = float(np.percentile(vals, 90))
    ratio = (2.0 * half) / cap_h
    if ratio >= TEXT_BLACK_RATIO:
        tier = "black"
    elif ratio >= TEXT_HEAVY_RATIO:
        tier = "heavy"
    elif ratio >= TEXT_BOLD_RATIO:
        tier = "bold"
    else:
        tier = "regular"
    label = "bold" if ratio >= TEXT_BOLD_RATIO else "regular"
    return {"label": label, "ratio": ratio, "tier": tier}


def _estimate_slant(text_mask):
    """从文字二值图估斜体剪切量（tan θ），正值=前倾斜体（/ 形，顶部偏右）。

    思路：搜索一个水平剪切量，使剪切后文字像素的「列对齐度」（各列计数平方和）最大——
    正体文字在列方向最密实；找到的最佳去斜剪切量取反即为原始斜度。标定误差 <0.03。
    掩膜像素过少或无明显斜度时返回 0.0。
    """
    if not TEXT_ITALIC_ENABLE or text_mask is None:
        return 0.0
    ys, xs = np.where(text_mask > 0)
    if len(ys) < 30:
        return 0.0
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    sub = text_mask[y0:y1 + 1, x0:x1 + 1].astype(np.int32)
    h, w = sub.shape
    if h < 8 or w < 8:
        return 0.0
    # 单字符/接近方形的框没有多列结构，剪切优化会产生伪峰（如单字符框测出 0.4）；
    # 斜体检测只对明显横排多字符文本（宽明显大于高）生效。
    if w < 1.5 * h:
        return 0.0
    fy, fx = np.where(sub > 0)
    if len(fy) < 30:
        return 0.0
    # 多行 OCR 框（合并了多行文字）：行投影里存在一条「较深且足够长」的贯穿空白带，
    # 把文字分成上下两块时才判为多行 → 不测斜体。原判据「任意两行前景间隔 ≥4px」
    # 会把中文单行文字笔画间的局部空隙（常 ≥4px，大字可达 20px+）全部误判为多行，
    # 导致斜体检测对所有中文单行恒返回 0、译图丢失斜体。
    row_counts = np.bincount(fy, minlength=h).astype(np.float64)
    if row_counts.max() > 0:
        blank_thr = max(2.0, row_counts.max() * 0.08)   # 行像素 < 峰值 8% 视为空白行
        blank = row_counts < blank_thr
        max_run, run = 0, 0
        for b in blank:
            run = run + 1 if b else 0
            if run > max_run:
                max_run = run
        # 空白带需 ≥ 字高 22%（且至少 6px）才视为行间空白；笔画间隙通常更短。
        if max_run >= max(6, int(0.22 * h)):
            return 0.0
    yc = (h - 1) / 2.0
    pad = int(0.7 * h) + 4
    ncols = w + 2 * pad

    def _coherence(sh_v):
        nx = (fx + sh_v * (fy - yc) + pad).astype(np.int32)
        np.clip(nx, 0, ncols - 1, out=nx)
        cols = np.bincount(nx, minlength=ncols).astype(np.float64)
        return float((cols * cols).sum())

    # 基线：正体（shear=0）的列对齐度。正体文字伪峰的增益通常 <1%，
    # 只有最佳剪切明显比正体更密实（>TEXT_ITALIC_GAIN）才视为真正去斜成功。
    coh0 = _coherence(0.0)
    best, best_sh = coh0, 0.0
    for sh in np.linspace(-0.6, 0.6, 49):
        coh = _coherence(sh)
        if coh > best:
            best, best_sh = coh, sh
    # 增益不足（伪峰）或结果贴搜索边界（趋势未收敛，不可信）→ 判正体。
    if best <= coh0 * (1.0 + TEXT_ITALIC_GAIN) or abs(best_sh) >= 0.59:
        return 0.0
    slant = -best_sh
    return slant if abs(slant) >= TEXT_ITALIC_MIN_SHEAR else 0.0


_FONT_MATCH_CACHE = {"candidates": None}


def _font_match_candidates():
    """字体族匹配的候选池：系统已有字体，跨族 + 跨字重，仅保留真实存在且可加载的。
    不联网下载、不训练——只用 C:\\Windows\\Fonts 现有字体，选与原图最像的。"""
    if _FONT_MATCH_CACHE["candidates"] is not None:
        return _FONT_MATCH_CACHE["candidates"]
    raw = [
        # 无衬线（含不同字重）
        r"C:\Windows\Fonts\msyhbd.ttc",      # 微软雅黑粗体（默认基准）
        r"C:\Windows\Fonts\msyh.ttc",        # 微软雅黑常规
        r"C:\Windows\Fonts\msyhl.ttc",       # 微软雅黑细体
        r"C:\Windows\Fonts\Dengb.ttf",       # 等线粗体
        r"C:\Windows\Fonts\Deng.ttf",        # 等线常规
        r"C:\Windows\Fonts\Dengl.ttf",       # 等线细体
        # 黑体族（更粗、更几何，贴 Heavy/Black 展示体）
        r"C:\Windows\Fonts\simhei.ttf",      # 黑体
        r"C:\Windows\Fonts\HYZhongHeiTi-197.ttf",  # 华文中黑（展示粗体）
        r"C:\Windows\Fonts\STXIHEI.TTF",     # 华文细黑
        # 衬线
        r"C:\Windows\Fonts\simsun.ttc",      # 宋体
        r"C:\Windows\Fonts\STSONG.TTF",      # 华文宋体
        r"C:\Windows\Fonts\STZHONGS.TTF",    # 华文中宋
        # 楷体 / 手写
        r"C:\Windows\Fonts\simkai.ttf",      # 楷体
        r"C:\Windows\Fonts\STKAITI.TTF",     # 华文楷体
        # 西文族（原文为西文时使用；含 CJK 时这些字体会出占位框，自动落选）
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\timesbd.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\georgia.ttf",
    ]
    out = []
    for p in raw:
        if p and os.path.isfile(p):
            try:
                ImageFont.truetype(p, 12)
                out.append(p)
            except Exception:
                pass
    _FONT_MATCH_CACHE["candidates"] = out
    return out


def _match_font_family(text, text_mask):
    """合成比对法：用原文 text 在各候选系统字体里渲染，归一化到原图文字掩膜 bbox 后
    算 IoU，选与原图字形/字重最贴合的字体路径。
    返回 None 表示用默认字体（文本为空 / 候选为空 / 掩膜过小 / 无明显更优）。
    保守门控：最优字体必须比「雅黑族」最优者高出 3% 才切换，避免噪声导致字体乱跳。
    """
    if not TEXT_FONT_MATCH or not text or text_mask is None:
        return None
    t = str(text).strip()
    if not t:
        return None
    cands = _font_match_candidates()
    if not cands:
        return None
    ys, xs = np.where(text_mask > 0)
    if len(ys) < 20:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h, w = y1 - y0 + 1, x1 - x0 + 1
    if h < 8 or w < 8:
        return None
    target = text_mask[y0:y1 + 1, x0:x1 + 1] > 0

    render_h = max(40, int(h * 2.0))
    pad_x = render_h
    img_w = max(w * 3 + 2 * pad_x, 300)
    scores = []
    for p in cands:
        try:
            fnt = ImageFont.truetype(p, render_h)
            img = Image.new("L", (img_w, render_h * 2), 255)
            ImageDraw.Draw(img).text((pad_x, render_h // 2), t, font=fnt, fill=0)
            rm = np.array(img) < 128
            rys, rxs = np.where(rm)
            if len(rys) < 5:
                scores.append((p, -1.0))
                continue
            r0, r1 = int(rys.min()), int(rys.max())
            c0, c1 = int(rxs.min()), int(rxs.max())
            crop = rm[r0:r1 + 1, c0:c1 + 1].astype(np.uint8)
            if crop.shape[0] < 2 or crop.shape[1] < 2:
                scores.append((p, -1.0))
                continue
            crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST) > 0
            inter = np.logical_and(target, crop).sum()
            union = np.logical_or(target, crop).sum()
            scores.append((p, (inter / union) if union else 0.0))
        except Exception:
            scores.append((p, -1.0))
    scores.sort(key=lambda x: -x[1])
    best_p, best_s = scores[0]
    if best_s <= 0:
        return None
    # 保守：不显著优于雅黑族就保持雅黑（稳定优先，避免字形乱跳）
    yahei = {r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc"}
    yahei_best = max((s for p, s in scores if p in yahei), default=-1.0)
    if yahei_best > 0 and best_s < yahei_best * 1.03:
        for p, s in scores:
            if p in yahei and s == yahei_best:
                return p
    return best_p


def draw_paragraphs_polys(image, paragraphs, orig_image, padding=4, font_min=8):
    """
    Draw translated text into original OCR line polygons with proper per-line alignment.
    Lines that are part of the same merge group use the same font size.

    Args:
        image: Inpainted image to draw on
        paragraphs: List of paragraphs, each containing lines
            [[{"text": "...", "merged_text": "...", "box": [[x,y], ...],
               "merge_group_id": int, "is_primary_line": bool}, ...], ...]
        orig_image: Original image for color extraction
        padding: Horizontal padding for text placement
        font_min: Minimum font size
    """
    has_alpha = image.mode == "RGBA"
    draw = ImageDraw.Draw(image)

    # Prepare OpenCV for color extraction
    orig_cv = cv2.cvtColor(np.array(orig_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    inpaint_cv = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)

    # Font setup：选跨平台中文字体（可缩放 + 含 CJK），避免回退到 PIL 位图默认字体。
    regular_font_path = _get_font_path()
    bold_font_path = _get_bold_font_path()

    def make_font(size, bold=False, font_path=None):
        size = max(font_min, int(size))
        if font_path:
            path = font_path
        else:
            path = bold_font_path if (bold and bold_font_path) else regular_font_path
        if path:
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
        return ImageFont.load_default()

    def resolve_font(style, out_text, src_text=""):
        """综合「合成字体族匹配 + 字重分级 + 译文脚本」选最终字体路径。
        - 族：合成匹配（与原图最像的系统已有字体）；
        - 字重：原图是 heavy/black 时，译文升到同级特粗——拉丁→Arial Black，
          CJK→黑体（simhei）；其余用合成匹配字体（粗体/常规按检测）。
        - CJK→Latin 粗体匹配：原图 CJK 粗体（如微软雅黑粗体 700）、译文拉丁时，
          用 Arial Bold（无衬线 700，与原图同字重级、风格接近）。不再把 bold 升到
          heavy/Arial Black——ariblk 字重过重(900)、几何感强，与原图差异大（用户反馈）。
        找不到字体则回退到匹配字体，保证始终有字可画、不溢出（字号由 fit 重算）。
        """
        matched = style.get("text_font_path")
        use_bold = bool(TEXT_FONT_WEIGHT and style.get("text_weight") == "bold")
        tier = style.get("text_weight_tier")
        src_cjk = _dominant_script(src_text) == "cjk"
        out_cjk = _dominant_script(out_text) == "cjk"
        # 候选按优先级：特粗 → CJK→Latin 粗体匹配 → 合成匹配字体 → 粗体默认 → 常规默认。
        # 逐个检查字形覆盖，选第一个完整覆盖 out_text 的，杜绝译文脚本与匹配字体不一致
        # 时出现的豆腐块 □（如原文 Latin 匹配到 arialbd，译文是 CJK 时 arialbd 缺字形）。
        candidates = []
        if tier in ("heavy", "black"):
            if not out_cjk and _HEAVY_LATIN_FONT:
                candidates.append(_HEAVY_LATIN_FONT)
            if _HEAVY_CJK_FONT:
                candidates.append(_HEAVY_CJK_FONT)
        elif tier == "bold" and src_cjk and not out_cjk and _LATIN_BOLD_FONT:
            # 原图 CJK 粗体 → 译文拉丁：Arial Bold 与原图同字重级、无衬线风格接近
            candidates.append(_LATIN_BOLD_FONT)
        if matched:
            candidates.append(matched)
        if use_bold and bold_font_path:
            candidates.append(bold_font_path)
        if regular_font_path:
            candidates.append(regular_font_path)
        for p in candidates:
            if p and not _font_missing_chars(p, out_text):
                return p
        return candidates[0] if candidates else regular_font_path

    was_rgba = has_alpha  # 记录原始模式，末尾若临时转了 RGBA 要转回

    # 样式（颜色/阴影/字重）按原始 OCR 框缓存：同框只提取一次，折行后多行复用，
    # 避免每个折行子行都跑一次 kmeans。
    style_cache = {}

    def get_style(box, text=""):
        if box is None:
            return {"text_color": (0, 0, 0), "has_shadow": False,
                    "text_weight": "regular", "text_weight_ratio": 0.0,
                    "text_weight_tier": "regular", "text_font_path": None}
        key = tuple(np.round(np.asarray(box, dtype=np.float32)).astype(int).flatten().tolist())
        if key in style_cache:
            return style_cache[key]
        box_i = np.asarray(box, dtype=np.int32)
        if TEXT_COLOR_FIX:
            style = extract_text_style_from_diff(box_i, orig_cv, inpaint_cv, text=text)
        else:
            style = {"text_color": extract_text_color_from_diff(box_i, orig_cv, inpaint_cv),
                     "has_shadow": False, "text_weight": "regular",
                     "text_weight_ratio": 0.0, "text_weight_tier": "regular",
                     "text_font_path": None}
        if os.environ.get("TEXT_STYLE_DEBUG"):
            import sys as _sys
            print(f"[style] box={box_i.tolist()} -> {style}", file=_sys.stderr, flush=True)
        style_cache[key] = style
        return style

    def cap_size(style, avail_h):
        """译文字号上限：取原图文字像素高度 × 系数；取不到墨迹时回退到框高 × 0.8。
        关闭 TEXT_FONT_SIZE_CAP 时返回 None（fit 不额外限制）。"""
        if not TEXT_FONT_SIZE_CAP:
            return None
        cap = style.get("ink_cap_h")
        try:
            if cap is not None and float(cap) > 0:
                return max(font_min, int(float(cap) * TEXT_FONT_SIZE_CAP_RATIO))
        except (TypeError, ValueError):
            pass
        return max(font_min, int(avail_h * 0.8))

    def v_bounds(style, box_arr):
        """垂直绘制容器：优先用原图文字墨迹的 y 带（跟随原图行位，避免相邻多行
        的 OCR 框在 y 方向重叠、各自框内居中导致译文行重叠），取不到墨迹时回退 OCR 框。
        返回 (y_top, y_bottom, avail_h)。"""
        iy0 = style.get("ink_y0"); iy1 = style.get("ink_y1")
        try:
            if iy0 is not None and iy1 is not None and float(iy1) > float(iy0) + 1.0:
                y_top, y_bottom = float(iy0), float(iy1)
                return y_top, y_bottom, max(1.0, y_bottom - y_top)
        except (TypeError, ValueError):
            pass
        y_top, y_bottom = float(box_arr[:, 1].min()), float(box_arr[:, 1].max())
        return y_top, y_bottom, max(1.0, y_bottom - y_top)

    def line_ink_bounds(line):
        """取该行原图文字墨迹的左右边界（绝对坐标），取不到返回 None。
        复用 get_style 缓存：对齐判定与绘制共享同一次样式提取，不重复计算。"""
        box = line.get("box")
        if box is None:
            return None
        st = get_style(np.asarray(box, dtype=np.float32), line.get("text", ""))
        x0, x1 = st.get("ink_x0"), st.get("ink_x1")
        if x0 is None or x1 is None:
            return None
        return (float(x0), float(x1))

    def draw_styled_text(x, y, text, font, style, y_center=None,
                         angle=0.0, rot_center=None):
        """按 style 把「阴影层 + 文字」画到临时 RGBA 层，再合成到 image。

        斜体：若 style 含 text_slant，先正体渲染整层（描边/阴影 + 文字），再按该剪切量
        对整层做水平剪切（绕文字垂直中心 y_center），得到与原图同角度的斜体；阴影/描边
        与文字一起被剪切，相对位置保持不变。
        旋转：angle 非零时绕 rot_center（图像坐标）整体旋转，跟随 OCR 框倾角。
        """
        nonlocal image, draw
        color = style["text_color"]
        slant = (float(style.get("text_slant", 0.0) or 0.0)
                 if TEXT_ITALIC_ENABLE else 0.0)
        has_sh = style.get("has_shadow", False) and TEXT_SHADOW_ENABLE

        # 全图尺寸透明层：阴影偏移 / 斜体剪切可能越界，全图层最稳妥，避免裁切
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        if has_sh:
            sc = style["shadow_color"]
            mode = style.get("shadow_mode", "directional")
            blur = (TEXT_SHADOW_BLUR_FORCED
                    if TEXT_SHADOW_BLUR_FORCED is not None
                    else style.get("shadow_blur", 0.0))
            if mode == "stroke":
                sw = max(1, int(style.get("shadow_stroke_width", 2)))
                # fill 透明 + stroke_fill：只画描边轮廓（不画实心字），文字随后画在上面
                ld.text((x, y), text, font=font, fill=(0, 0, 0, 0),
                        stroke_width=sw, stroke_fill=(*sc, TEXT_SHADOW_ALPHA))
            elif style.get("shadow_offset"):
                dx, dy = style["shadow_offset"]
                dx = int(round(dx * TEXT_SHADOW_OFFSET_SCALE))
                dy = int(round(dy * TEXT_SHADOW_OFFSET_SCALE))
                if dx != 0 or dy != 0:
                    ld.text((x + dx, y + dy), text, font=font,
                            fill=(*sc, TEXT_SHADOW_ALPHA))
            if blur and blur > 0:
                layer = layer.filter(ImageFilter.GaussianBlur(blur))
                ld = ImageDraw.Draw(layer)
        # 文字画在阴影之上（模糊之后），保持清晰
        if isinstance(color, (tuple, list)) and len(color) == 3:
            fill = (*color, 255)
        else:
            fill = color
        ld.text((x, y), text, font=font, fill=fill)

        # 斜体剪切：绕 y_center 水平剪切，顶部向右偏 = 前倾斜体（/）。
        if abs(slant) > 1e-3:
            if y_center is None:
                y_center = y + _text_line_height(ld, font) / 2.0
            # AFFINE 为逆变换：输出 (X,Y) 取输入 (X - slant*(Y - yc), Y)
            layer = layer.transform(image.size, Image.AFFINE,
                                    (1, -slant, slant * y_center, 0, 1, 0),
                                    fillcolor=(0, 0, 0, 0))
        # 整体旋转：绕文本块中心旋转，跟随 OCR 框倾角（如 44.png 的 NEW）。
        # Pillow rotate(θ) 为逆时针；OCR 顶边倾角 angle 为正表示文本顺时针倾斜，
        # 故取 -angle 与之对齐。
        if abs(angle) > TEXT_ROTATION_MIN_DEG and rot_center is not None:
            try:
                layer = layer.rotate(-float(angle), resample=Image.BICUBIC,
                                     center=(float(rot_center[0]), float(rot_center[1])),
                                     expand=False, fillcolor=(0, 0, 0, 0))
            except Exception:
                pass
        if image.mode != "RGBA":
            image = image.convert("RGBA")
            draw = ImageDraw.Draw(image)
        image = Image.alpha_composite(image, layer)
        draw = ImageDraw.Draw(image)

    def draw_arc_text(text, style, fpath, use_bold, max_size):
        """若原图墨迹基线呈弧线（各列质心偏离直线 ≥ ARC_MIN_DEV），则把译文沿该弧线
        逐字旋转贴合绘制（如 42.png 右上「$90 VALUE」）。不是弧线返回 None，走常规绘制。"""
        nonlocal image
        if not ARC_TEXT_ENABLE or not text:
            return None
        cents = style.get("ink_col_centroids")
        if not cents:
            return None
        # 只采信墨迹足够的列（避免升降笔/残缺列导致质心跳变误判为弧）。
        pts = [(c[0], c[1]) for c in cents if len(c) >= 3 and int(c[2]) >= 2]
        if len(pts) < 4:
            return None
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)
        span = float(xs.max() - xs.min())
        if span < ARC_MIN_SPAN:
            return None
        try:
            coeffs = np.polyfit(xs, ys, 2)
            a, b, c0 = coeffs
            qres = float(np.abs(np.polyval(coeffs, xs) - ys).max())
            line = np.polyfit(xs, ys, 1)
            dev = float(np.abs(np.polyval(coeffs, xs) - np.polyval(line, xs)).max())
        except Exception:
            return None
        # 真弧线：偏离直线够大（dev）且二次拟合残差小（qres）。紧邻双线渗入时 qres 很大 → 排除。
        if os.environ.get("TEXT_STYLE_DEBUG"):
            try:
                import json as _json
                with open(r"F:\AI\image-translator\_local_setup\logs\arc_debug.jsonl",
                          "a", encoding="utf-8") as _af:
                    _af.write(_json.dumps({
                        "text": text, "ix0": float(xs.min()), "ix1": float(xs.max()),
                        "coeffs": [float(a), float(b), float(c0)],
                        "dev": float(dev), "qres": float(qres), "span": float(span),
                        "npts": len(pts),
                        "centroids": [[float(p[0]), float(p[1])] for p in pts],
                    }, ensure_ascii=False) + "\n")
            except Exception:
                pass
        if dev < ARC_MIN_DEV or qres > ARC_MAX_RESID:
            return None
        ix0, ix1 = float(xs.min()), float(xs.max())
        avail = span
        size = int(max_size) if max_size is not None else max(font_min, int(avail / max(len(text), 1)))
        size = max(font_min, size)
        font = make_font(size, bold=use_bold, font_path=fpath)
        widths = [float(font.getlength(ch)) for ch in text]
        total = sum(widths)
        if total > avail and total > 0:
            size = max(font_min, int(size * avail / total * 0.97))
            font = make_font(size, bold=use_bold, font_path=fpath)
            widths = [float(font.getlength(ch)) for ch in text]
            total = sum(widths)
        start_x = ix0 + (avail - total) / 2.0

        # 徽章弧形文字本质上沿一段圆弧。优先做圆拟合：残差小则沿圆绘制，逐字按切线旋转，
        # 比抛物线更贴合真实曲率（抛物线近似圆弧时旋转角偏小、看起来接近水平）。
        use_circle = False
        ccx = ccy = 0.0
        cR = 0.0
        cside = 1.0
        try:
            _A = np.column_stack([xs, ys, np.ones_like(xs)])
            _sol, *_ = np.linalg.lstsq(_A, -(xs ** 2 + ys ** 2), rcond=None)
            _D, _E, _F = _sol
            _cR2 = (_D ** 2 + _E ** 2) / 4.0 - _F
            if _cR2 > 0:
                ccx, ccy = -_D / 2.0, -_E / 2.0
                cR = float(np.sqrt(_cR2))
                _cres = np.abs(np.sqrt((xs - ccx) ** 2 + (ys - ccy) ** 2) - cR)
                # 质心含字符形状噪声，残差放宽到 12（与 qres 阈值一致）；真圆弧残差通常 <12，
                # 弯弯曲曲的非圆弧残差会很大 → 仍回退抛物线。
                if cR > span * 0.4 and float(_cres.mean()) < 12.0:
                    use_circle = True
                    cside = 1.0 if float(ys.mean()) > ccy else -1.0
        except Exception:
            use_circle = False

        color = style.get("text_color") or (0, 0, 0)
        fill = (*color, 255) if isinstance(color, (tuple, list)) and len(color) == 3 else color
        has_sh = (style.get("has_shadow", False) and TEXT_SHADOW_ENABLE
                  and bool(style.get("shadow_offset")))
        sh_dx = sh_dy = 0
        sh_fill = (0, 0, 0, TEXT_SHADOW_ALPHA)
        if has_sh:
            odx, ody = style["shadow_offset"]
            sh_dx = int(round(odx * TEXT_SHADOW_OFFSET_SCALE))
            sh_dy = int(round(ody * TEXT_SHADOW_OFFSET_SCALE))
            sc = style.get("shadow_color") or (0, 0, 0)
            sh_fill = (*sc, TEXT_SHADOW_ALPHA) if isinstance(sc, (tuple, list)) and len(sc) == 3 else sc

        if image.mode != "RGBA":
            image = image.convert("RGBA")
        W, H = image.size
        sh_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        tx_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        pad = max(6, int(size * 0.4))

        cx = start_x
        for ch, w in zip(text, widths):
            bb = font.getbbox(ch)
            cw = bb[2] - bb[0]; chh = bb[3] - bb[1]
            cxc = cx + w / 2.0
            if use_circle:
                _dx = cxc - ccx
                _disc = max(0.0, cR * cR - _dx * _dx)
                _sq = float(np.sqrt(_disc))
                cy = ccy + cside * _sq
                ang = math.degrees(math.atan(-_dx / _sq)) if _sq > 1e-6 else 90.0
            else:
                cy = a * cxc * cxc + b * cxc + c0
                ang = math.degrees(math.atan(2 * a * cxc + b))
            if cw > 0 and chh > 0:
                sub = Image.new("RGBA", (cw + pad * 2, chh + pad * 2), (0, 0, 0, 0))
                ImageDraw.Draw(sub).text((pad - bb[0], pad - bb[1]), ch, font=font, fill=fill)
                sub = sub.rotate(-ang, resample=Image.BICUBIC, expand=True)
                sw, sh = sub.size
                tx_layer.alpha_composite(sub, (int(round(cxc - sw / 2)), int(round(cy - sh / 2))))
                if has_sh:
                    sub2 = Image.new("RGBA", (cw + pad * 2, chh + pad * 2), (0, 0, 0, 0))
                    ImageDraw.Draw(sub2).text((pad - bb[0], pad - bb[1]), ch, font=font, fill=sh_fill)
                    sub2 = sub2.rotate(-ang, resample=Image.BICUBIC, expand=True)
                    sw2, sh2 = sub2.size
                    sh_layer.alpha_composite(sub2, (int(round(cxc - sw2 / 2)) + sh_dx,
                                                   int(round(cy - sh2 / 2)) + sh_dy))
            cx += w
        if has_sh:
            image = Image.alpha_composite(image, sh_layer)
        image = Image.alpha_composite(image, tx_layer)
        if os.environ.get("TEXT_STYLE_DEBUG"):
            import sys as _sys
            print(f"[arc] {text[:24]!r} size={size} dev={dev:.1f} qres={qres:.1f} "
                  f"span={span:.0f} ix0={ix0:.0f} ix1={ix1:.1f} "
                  f"circle={'Y R=%.0f' % cR if use_circle else 'N'} chars={len(text)}",
                  file=_sys.stderr, flush=True)
        return size

    def draw_text_block(text, box, alignment, font_size_hint=None, src_text="", angle=None):
        """在 box（原 OCR 行框）内折行绘制 text，返回实际字号。

        硬约束：所有折行都限制在 box 内部（水平 + 垂直），绝不向外扩展区域，
        因此不会溢出背景图形（如 33.png 的圆圈）或把相邻文字挤出原位。
        font_size_hint 给定时强制用该字号（合并组统一字号），否则搜索最大可行字号。
        """
        box_arr = np.asarray(box, dtype=np.float32)
        if len(box_arr) < 3 or not text:
            return font_min
        x_left, x_right = box_arr[:, 0].min(), box_arr[:, 0].max()
        avail_w = max(1, x_right - x_left - 2 * padding)

        style = get_style(box_arr, src_text)
        # 垂直容器优先用原图墨迹 y 带（跟随原图行位，避免相邻行框重叠导致译文重叠）
        y_top, y_bottom, avail_h = v_bounds(style, box_arr)
        # 旋转角：跟随 OCR 4 点框倾角（如 44.png 的 NEW），绕文本块中心旋转。
        _angle = (float(angle) if angle is not None else _box_angle_deg(box_arr)) if TEXT_ROTATION_ENABLE else 0.0
        _rot_cx = (x_left + x_right) / 2.0
        fpath = resolve_font(style, text, src_text)
        use_bold = bool(TEXT_FONT_WEIGHT and style.get("text_weight") == "bold")
        # 弧形文字（如 42.png 的「$90 VALUE」）：检测到弧线基线则沿弧逐字绘制并提前返回，
        # 不再走折行/居中流程（弧线无「行」的概念）。
        _arc_size = draw_arc_text(text, style, fpath, use_bold, cap_size(style, avail_h))
        if _arc_size is not None:
            return _arc_size

        if font_size_hint is not None:
            size = max(font_min, int(font_size_hint))
            font = make_font(size, font_path=fpath)
            lines = wrap_text(draw, text, font, avail_w) if TEXT_WRAP_FIT else [text]
        else:
            size, lines, font = fit_wrapped_font(
                draw, text, fpath, avail_w, avail_h,
                font_min=font_min, line_spacing=TEXT_LINE_SPACING, wrap=TEXT_WRAP_FIT,
                max_font_size=cap_size(style, avail_h))

        if os.environ.get("TEXT_STYLE_DEBUG"):
            import sys as _sys
            print(f"[fit] {text[:24]!r} size={size} n={len(lines)} "
                  f"bold={use_bold} tier={style.get('text_weight_tier')} "
                  f"font={os.path.basename(fpath) if fpath else '?'} "
                  f"region={int(avail_w)}x{int(avail_h)}",
                  file=_sys.stderr, flush=True)

        lh = _text_line_height(draw, font)
        block_h = lh * TEXT_LINE_SPACING * len(lines)
        # 整块在框内垂直居中；行数增多时只会占用框内高度，不会向下溢出
        y_start = y_top + (avail_h - block_h) / 2
        for i, ln in enumerate(lines):
            ln_w = draw.textlength(ln, font=font)
            if alignment == "center":
                lx = x_left + (avail_w - ln_w) / 2 + padding
            elif alignment == "left":
                lx = x_left + padding
            else:  # right
                lx = x_right - ln_w - padding
            ly = y_start + i * lh * TEXT_LINE_SPACING
            draw_styled_text(lx, ly, ln, font, style, y_center=ly + lh / 2.0,
                             angle=_angle, rot_center=(_rot_cx, y_top + avail_h / 2.0))
        return size

    # 全局对齐判定：对齐是「视觉文本块」的属性，可能跨 OCR 段落——如 2.png 的标题两行
    # 被拆成两个单段，每段仅 1 行，单段内无法判居中。把全图所有有墨迹的行按垂直邻近
    # 聚类成块，块内 ≥2 行用「共享中心轴 / 左边缘 / 右边缘」判对齐，跨段的居中标题也能
    # 正确居中；单行块回退到自身 OCR 框留白法。结果按 (para_idx, line_idx) 缓存，绘制时
    # 优先取全局值，取不到再用局部判定兜底。
    global_align = {}
    _inked = []
    for _pi, _para in enumerate(paragraphs):
        for _li, _line in enumerate(_para):
            if not _line.get("box"):
                continue
            _ib = line_ink_bounds(_line)
            if _ib is None:
                continue
            _b = np.asarray(_line["box"], dtype=np.float32)
            _inked.append((_pi, _li, float(_b[:, 1].min()), float(_b[:, 1].max()), _ib, _b))
    _inked.sort(key=lambda t: t[2])
    _blocks = []
    _cur = []
    for _it in _inked:
        if not _cur:
            _cur = [_it]
            continue
        _prev = _cur[-1]
        _gap = _it[2] - _prev[3]  # next.top - prev.bottom
        _thresh = max(30.0, 0.8 * max(_prev[3] - _prev[2], _it[3] - _it[2]))
        if _gap <= _thresh:
            _cur.append(_it)
        else:
            _blocks.append(_cur)
            _cur = [_it]
    if _cur:
        _blocks.append(_cur)
    for _blk in _blocks:
        _al = _alignment_from_ink([(it[5], it[4]) for it in _blk])
        for _it in _blk:
            global_align[(_it[0], _it[1])] = _al

    # Process each paragraph
    for para_idx, para in enumerate(paragraphs):
        if not para:
            continue

        # Group lines by merge_group_id
        merge_groups = {}  # {group_id: [line_indices]}
        standalone_lines = []  # Line indices not in any group

        for line_idx, line in enumerate(para):
            group_id = line.get("merge_group_id")
            if group_id is not None:
                if group_id not in merge_groups:
                    merge_groups[group_id] = []
                merge_groups[group_id].append(line_idx)
            else:
                standalone_lines.append(line_idx)

        # Calculate paragraph bounds for alignment
        para_boxes = [np.array(line["box"]) for line in para if line.get("box")]
        if not para_boxes:
            continue

        para_left = min(box[:, 0].min() for box in para_boxes)
        para_right = max(box[:, 0].max() for box in para_boxes)
        para_width = para_right - para_left

        # Process merge groups (lines that were merged together)
        for group_id, line_indices in merge_groups.items():
            group_lines = [para[idx] for idx in line_indices]

            # Calculate combined bounds for the group
            group_boxes = [np.array(line["box"]) for line in group_lines if line.get("box")]
            if not group_boxes:
                continue

            # Get all lines with actual text to draw (keep para indices for global align lookup)
            draw_indices = [idx for idx in line_indices
                            if para[idx].get("is_primary_line") and para[idx].get("merged_text", "").strip()
                            and not para[idx].get("preserve")]
            lines_to_draw = [para[idx] for idx in draw_indices]

            if not lines_to_draw:
                continue

            # 组对齐：局部按组内各行墨迹判；优先用全局跨段结果（处理标题被拆成多个单段的情况）
            group_alignment = _alignment_from_ink(
                [(line.get("box"), line_ink_bounds(line)) for line in lines_to_draw])
            group_alignment = global_align.get((para_idx, draw_indices[0]), group_alignment)
            if os.environ.get("TEXT_STYLE_DEBUG"):
                import sys as _sys
                print(f"[align] para={para_idx} group={group_id} n_draw={len(lines_to_draw)} -> {group_alignment}", file=_sys.stderr, flush=True)

            # Phase 3: 取整段候选（同组各行相同）；无候选则 sentinel=None 走现有 per-line 文本
            cand_list = None
            for _ln in lines_to_draw:
                _mc = _ln.get("merged_candidates")
                if _mc:
                    cand_list = _mc
                    break
            if not cand_list:
                cand_list = [None]

            # 组内行框宽度（多行候选按此比例拆词）
            _gw = []
            for _ln in lines_to_draw:
                _b = np.array(_ln["box"], dtype=np.float32) if _ln.get("box") is not None else np.zeros((0, 2))
                _gw.append(max(1.0, float(_b[:, 0].max() - _b[:, 0].min())) if len(_b) >= 3 else 1.0)
            _gw = np.array(_gw, dtype=float)
            _n = len(lines_to_draw)

            # 对每个候选：拆词到各行 → 各行 fit 最大字号 → 取组内 min；选 min 最大的候选
            best_idx, best_size = 0, -1
            cand_per_line = []
            cand_sizes = []
            for ci, c in enumerate(cand_list):
                sizes = []
                per_line = []
                for li, line in enumerate(lines_to_draw):
                    box = np.array(line["box"], dtype=np.float32)
                    if c is None:
                        text = line.get("merged_text", "").strip()
                    elif _n == 1:
                        text = c
                    else:
                        parts = proportional_word_split(c, _n, _gw)
                        text = parts[li] if li < len(parts) else ""
                    per_line.append(text)
                    if not text or len(box) < 3:
                        sizes.append(font_min)
                        continue
                    avail_w = max(1, box[:, 0].max() - box[:, 0].min() - 2 * padding)
                    st = get_style(box, line.get("text", ""))
                    _, _, avail_h = v_bounds(st, box)
                    fpath = resolve_font(st, text, line.get("text", ""))
                    s, _, _ = fit_wrapped_font(
                        draw, text, fpath, avail_w, avail_h,
                        font_min=font_min, line_spacing=TEXT_LINE_SPACING, wrap=TEXT_WRAP_FIT,
                        max_font_size=cap_size(st, avail_h))
                    sizes.append(s)
                gsz = max(font_min, int(min(sizes))) if sizes else font_min
                cand_per_line.append(per_line)
                cand_sizes.append(gsz)
                if gsz > best_size:
                    best_size, best_idx = gsz, ci
            group_font_size = best_size
            if os.environ.get("TEXT_STYLE_DEBUG"):
                import sys as _sys
                _show = [f"{ci}:{(c if c is not None else lines_to_draw[0].get('merged_text',''))!r}@{cand_sizes[ci]}"
                         for ci, c in enumerate(cand_list)]
                print(f"[cand] para={para_idx} group={group_id} n={_n} "
                      f"{' '.join(_show)} -> #{best_idx}", file=_sys.stderr, flush=True)

            # 用选中的候选绘制整组（统一字号 = best_size）
            for li, line in enumerate(lines_to_draw):
                text = cand_per_line[best_idx][li] if li < len(cand_per_line[best_idx]) else ""
                if not text:
                    continue
                box = np.array(line["box"], dtype=np.float32)
                if len(box) < 3:
                    continue
                draw_text_block(text, box, group_alignment, font_size_hint=group_font_size,
                                src_text=line.get("text", ""),
                                angle=line.get("src_angle", 0.0))

        # Process standalone lines (not part of any merge group)
        for line_idx in standalone_lines:
            line = para[line_idx]

            # Skip lines without primary text
            if not line.get("is_primary_line"):
                continue
            # 保留行（金额/商品本体文字）：不重绘译文，原图像素已在 inpaint 阶段保留。
            if line.get("preserve"):
                continue

            base_text = line.get("merged_text", "").strip() or line.get("text", "").strip()

            box = np.array(line["box"], dtype=np.float32)
            if len(box) < 3 or not base_text:
                continue

            # 水平对齐：以本段所有行墨迹的公共左右边界为容器，跟随原图
            # （左/右/居中都保留），不强制左对齐；取不到墨迹时回退到 OCR 框边缘。
            line_alignment = _alignment_from_ink(
                [(l.get("box"), line_ink_bounds(l)) for l in para if l.get("box")])
            line_alignment = global_align.get((para_idx, line_idx), line_alignment)
            if os.environ.get("TEXT_STYLE_DEBUG"):
                import sys as _sys
                print(f"[align] para={para_idx} standalone para_lines={len([l for l in para if l.get('box')])} -> {line_alignment}", file=_sys.stderr, flush=True)

            # Phase 3: 对每个候选算可容纳字号，选最大的；无候选时 [None] 等价原逻辑
            cand_list = line.get("merged_candidates") or [None]
            best_text, best_size = base_text, -1
            cand_sizes = []
            for c in cand_list:
                t = c if c is not None else base_text
                avail_w = max(1, box[:, 0].max() - box[:, 0].min() - 2 * padding)
                st = get_style(box, line.get("text", ""))
                _, _, avail_h = v_bounds(st, box)
                fpath = resolve_font(st, t, line.get("text", ""))
                s, _, _ = fit_wrapped_font(draw, t, fpath, avail_w, avail_h,
                                           font_min=font_min, line_spacing=TEXT_LINE_SPACING, wrap=TEXT_WRAP_FIT,
                                           max_font_size=cap_size(st, avail_h))
                cand_sizes.append(s)
                if s > best_size:
                    best_size, best_text = s, t
            if os.environ.get("TEXT_STYLE_DEBUG"):
                import sys as _sys
                _show = [f"{ci}:{(c if c is not None else base_text)!r}@{sz}"
                         for ci, (c, sz) in enumerate(zip(cand_list, cand_sizes))]
                print(f"[cand] para={para_idx} standalone {' '.join(_show)} -> best={best_text!r}",
                      file=_sys.stderr, flush=True)
            draw_text_block(best_text, box, line_alignment, font_size_hint=best_size,
                            src_text=line.get("text", ""),
                            angle=line.get("src_angle", 0.0))

    # 若原图是 RGB、画阴影时临时转了 RGBA，这里转回 RGB 保持输出一致
    if not was_rgba and image.mode == "RGBA":
        image = image.convert("RGB")
    return image

def merge_translations_enhanced(merged_ocr_results, ocr_line_results):
    """
    Enhanced translation merger with multiple strategies:
    1. Character-level alignment for better accuracy
    2. Punctuation-aware splitting
    3. Special handling for short translations
    4. Fallback strategies for edge cases
    """
    for entry in merged_ocr_results:
        group_ids = entry["group_indices"]
        translated_text = entry["merged_text"].strip()

        if not translated_text or not group_ids:
            continue

        # Single element - direct assignment
        if len(group_ids) == 1:
            ocr_line_results[group_ids[0]]["merged_text"] = translated_text
            continue

        # Choose strategy based on translation characteristics
        strategy = determine_strategy(translated_text, group_ids, ocr_line_results)

        if strategy == "punctuation":
            distribute_by_punctuation(translated_text, group_ids, ocr_line_results)
        elif strategy == "character_ratio":
            distribute_by_character_ratio(translated_text, group_ids, ocr_line_results)
        elif strategy == "word_geometric":
            distribute_by_word_geometry(translated_text, group_ids, ocr_line_results)
        else:  # fallback
            distribute_by_word_geometry(translated_text, group_ids, ocr_line_results)

    return ocr_line_results


def determine_strategy(translated_text, group_ids, ocr_line_results):
    """
    Intelligently choose distribution strategy based on content
    """
    # Count natural break points (punctuation)
    punctuation_count = sum(1 for c in translated_text if c in '.,;:!?—')

    # If punctuation matches or is close to group count, use punctuation strategy
    if abs(punctuation_count - len(group_ids)) <= 1 and punctuation_count > 0:
        return "punctuation"

    # Get original text to compare character counts
    original_chars = sum(len(ocr_line_results[gid].get("text", "")) for gid in group_ids)
    translated_chars = len(translated_text)

    # If similar character counts, use character ratio (works well for similar languages)
    ratio = translated_chars / max(original_chars, 1)
    if 0.5 <= ratio <= 2.0:  # Not too different in length
        return "character_ratio"

    # Default: word-based geometric distribution
    return "word_geometric"


def distribute_by_punctuation(translated_text, group_ids, ocr_line_results):
    """
    Split translation by punctuation marks and assign to elements
    """
    # Split by sentence-ending punctuation while keeping delimiters
    segments = re.split(r'([.!?。！？]+\s*)', translated_text)

    # Merge delimiters back with their segments
    merged_segments = []
    for i in range(0, len(segments), 2):
        if i + 1 < len(segments):
            merged_segments.append(segments[i] + segments[i + 1])
        elif segments[i].strip():
            merged_segments.append(segments[i])

    # If no segments or mismatch, fall back
    if not merged_segments or len(merged_segments) > len(group_ids):
        return distribute_by_word_geometry(translated_text, group_ids, ocr_line_results)

    # Assign segments to elements
    for i, gid in enumerate(group_ids):
        if i < len(merged_segments):
            ocr_line_results[gid]["merged_text"] = merged_segments[i].strip()
        else:
            ocr_line_results[gid]["merged_text"] = ""


def distribute_by_character_ratio(translated_text, group_ids, ocr_line_results):
    """
    Distribute based on original character count ratios
    More accurate than word count for similar-length languages
    """
    # Get original character counts
    original_lengths = []
    for gid in group_ids:
        original_text = ocr_line_results[gid].get("text", "")
        original_lengths.append(len(original_text.strip()))

    total_original = sum(original_lengths)
    if total_original == 0:
        return distribute_by_word_geometry(translated_text, group_ids, ocr_line_results)

    # Calculate character allocation for each element
    translated_chars = len(translated_text)
    char_allocations = []

    for length in original_lengths:
        ratio = length / total_original
        char_allocations.append(max(1, int(ratio * translated_chars)))

    # Adjust for rounding errors
    total_allocated = sum(char_allocations)
    diff = translated_chars - total_allocated
    if diff != 0:
        # Add/remove from largest allocation
        max_idx = np.argmax(char_allocations)
        char_allocations[max_idx] += diff

    # Split translation by character count, respecting word boundaries
    char_idx = 0
    words = translated_text.split()
    word_idx = 0

    for gid, target_chars in zip(group_ids, char_allocations):
        chunk_words = []
        chunk_length = 0

        # Collect words until we reach target character count
        while word_idx < len(words) and chunk_length < target_chars:
            word = words[word_idx]
            chunk_words.append(word)
            chunk_length += len(word) + 1  # +1 for space
            word_idx += 1

        ocr_line_results[gid]["merged_text"] = " ".join(chunk_words)

    # Assign any remaining words to last element
    if word_idx < len(words):
        last_gid = group_ids[-1]
        remaining = " ".join(words[word_idx:])
        if ocr_line_results[last_gid]["merged_text"]:
            ocr_line_results[last_gid]["merged_text"] += " " + remaining
        else:
            ocr_line_results[last_gid]["merged_text"] = remaining


def distribute_by_word_geometry(translated_text, group_ids, ocr_line_results):
    """
    Your original approach - distribute by geometric proportions
    Enhanced with better edge case handling
    """
    # Gather box geometry
    boxes = []
    for gid in group_ids:
        poly = np.array(ocr_line_results[gid].get("box", []))
        if len(poly) == 0:
            boxes.append((1, 1))
            continue
        x_min, y_min = poly[:, 0].min(), poly[:, 1].min()
        x_max, y_max = poly[:, 0].max(), poly[:, 1].max()
        boxes.append((x_max - x_min, y_max - y_min))

    widths = np.array([w for w, _ in boxes])
    heights = np.array([h for _, h in boxes])

    # Determine orientation
    total_width = widths.sum()
    total_height = heights.sum()
    orientation = "vertical" if total_height > total_width * 1.5 else "horizontal"

    # Word-level distribution
    trans_words = translated_text.split()
    total_words = len(trans_words)

    if total_words == 0:
        return

    if total_words == 1:
        # One-word translation: assign to dominant box
        dominant_idx = np.argmax(heights if orientation == "vertical" else widths)
        for j, gid in enumerate(group_ids):
            ocr_line_results[gid]["merged_text"] = translated_text if j == dominant_idx else ""
        return

    # Multi-word: proportional allocation
    geom_sizes = heights if orientation == "vertical" else widths
    geom_sizes = np.maximum(geom_sizes, 1e-3)
    proportions = geom_sizes / geom_sizes.sum()

    # Calculate word counts per element (ensure at least 1 word per element if possible)
    num_elements = len(group_ids)
    word_counts = np.zeros(num_elements, dtype=int)

    # First pass: proportional distribution
    for i in range(num_elements):
        word_counts[i] = max(1, int(proportions[i] * total_words))

    # Adjust for rounding
    allocated = word_counts.sum()
    if allocated < total_words:
        remaining = total_words - allocated
        top_indices = np.argsort(proportions)[-remaining:]
        for idx in top_indices:
            word_counts[idx] += 1
    elif allocated > total_words:
        excess = allocated - total_words
        for _ in range(excess):
            for idx in np.argsort(proportions):
                if word_counts[idx] > 1:
                    word_counts[idx] -= 1
                    break

    # Assign words
    word_idx = 0
    for gid, count in zip(group_ids, word_counts):
        chunk = " ".join(trans_words[word_idx:word_idx + count])
        word_idx += count
        ocr_line_results[gid]["merged_text"] = chunk


# ============================================================================
# Alternative: Alignment-based approach using dynamic programming
# ============================================================================

def merge_translations_alignment(merged_ocr_results, ocr_line_results):
    """
    Use character-level alignment (similar to sequence alignment in bioinformatics)
    Best for languages with very different character systems (e.g., English → Japanese)
    """
    for entry in merged_ocr_results:
        group_ids = entry["group_indices"]
        translated_text = entry["merged_text"].strip()

        if not translated_text or not group_ids:
            continue

        if len(group_ids) == 1:
            ocr_line_results[group_ids[0]]["merged_text"] = translated_text
            continue

        # Get original texts
        original_texts = [ocr_line_results[gid].get("text", "") for gid in group_ids]
        original_lengths = [len(t) for t in original_texts]
        total_original = sum(original_lengths)

        if total_original == 0:
            # Equal distribution
            words = translated_text.split()
            words_per_element = len(words) // len(group_ids)
            remainder = len(words) % len(group_ids)

            word_idx = 0
            for i, gid in enumerate(group_ids):
                count = words_per_element + (1 if i < remainder else 0)
                chunk = " ".join(words[word_idx:word_idx + count])
                ocr_line_results[gid]["merged_text"] = chunk
                word_idx += count
            continue

        # Use original length ratios to split translation
        translated_words = translated_text.split()
        total_words = len(translated_words)

        word_allocations = []
        for length in original_lengths:
            ratio = length / total_original
            word_allocations.append(max(1, int(ratio * total_words)))

        # Adjust allocations
        total_allocated = sum(word_allocations)
        diff = total_words - total_allocated

        if diff > 0:
            # Distribute extra words to largest elements
            for _ in range(diff):
                max_idx = np.argmax(original_lengths)
                word_allocations[max_idx] += 1
                original_lengths[max_idx] = 0  # Prevent re-selection
        elif diff < 0:
            # Remove words from smallest allocations
            for _ in range(-diff):
                for i in np.argsort(word_allocations):
                    if word_allocations[i] > 1:
                        word_allocations[i] -= 1
                        break

        # Assign words
        word_idx = 0
        for gid, count in zip(group_ids, word_allocations):
            chunk = " ".join(translated_words[word_idx:word_idx + count])
            ocr_line_results[gid]["merged_text"] = chunk
            word_idx += count

def draw_each_box_and_save(img_bytes, ocr_para_trans_results, output_dir="outputs"):
    """
    Draw bounding boxes for OCR/translated text.
    - Handles both single dict entries and list-of-word entries.
    - Saves individual cropped images, final overlay image, and combined merged text.
    """
    os.makedirs(output_dir, exist_ok=True)
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img_cv = np.array(image)

    merged_texts = []
    final_img = img_cv.copy()

    for i, entry in enumerate(ocr_para_trans_results):
        # --- Determine if entry is a list (paragraph) or dict (single box)
        if isinstance(entry, list):
            # Merge all word boxes into one bounding polygon
            all_pts = np.vstack([np.array(word["box"]) for word in entry if "box" in word])
            box = all_pts.astype(np.int32)
            merged_text = " ".join(
                [w.get("merged_text", w.get("text", "")) for w in entry if w.get("text")]
            ).strip()
        elif isinstance(entry, dict):
            box = np.array(entry.get("box", []), dtype=np.int32)
            merged_text = entry.get("merged_text", entry.get("text", "")).strip()
        else:
            print(f"⚠️ Skipping invalid entry at index {i}: {type(entry)}")
            continue

        if box.size == 0:
            continue

        merged_texts.append(merged_text)

        # Compute bounding rectangle for all points (ensures one clean box)
        x_min, y_min = np.min(box[:, 0]), np.min(box[:, 1])
        x_max, y_max = np.max(box[:, 0]), np.max(box[:, 1])
        rect = np.array([[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]], dtype=np.int32)

        # --- Individual image with one box ---
        img_copy = img_cv.copy()
        overlay = img_copy.copy()
        cv2.polylines(img_copy, [rect], isClosed=True, color=(255, 0, 0), thickness=3)
        cv2.fillPoly(overlay, [rect], (255, 0, 0))
        # cv2.addWeighted(overlay, 0.15, img_copy, 0.85, 0, img_copy)

        out_path = os.path.join(output_dir, f"box_{i+1:03d}.png")
        Image.fromarray(img_copy).save(out_path)

        # --- Add to combined overlay image ---
        cv2.polylines(final_img, [rect], isClosed=True, color=(255, 0, 0), thickness=3)

    # --- Save combined overlay image ---
    final_path = os.path.join(output_dir, "final.png")
    Image.fromarray(final_img).save(final_path)

    # --- Save all merged texts ---
    combined_text = " ".join(merged_texts).strip()
    text_path = os.path.join(output_dir, "merged_texts.txt")
    with open(text_path, "w", encoding="utf-8") as f:
        f.write(combined_text + "\n")

    print(f"✅ Saved {len(merged_texts)} boxes, final.png, and merged_texts.txt in '{output_dir}'")
    return combined_text, final_path
