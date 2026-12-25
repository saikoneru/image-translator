"""
API-based translation worker (DeepL).

Replaces the 7B multimodal translation worker, which does not fit on a 6GB
Pascal GPU. Implements both endpoints the pipeline may call:
  - POST /translate              (text only, used by pipeline.py)
  - POST /multimodal_translate   (text + image, used by streaming_pipeline.py)
The image is accepted but not used, because DeepL is text-only.
"""

import json
import os
import time
import traceback
from abc import ABC, abstractmethod
from typing import Any, Dict, List

import requests
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

DEEPL_ENDPOINT_FREE = "https://api-free.deepl.com/v2/translate"
DEEPL_ENDPOINT_PRO = "https://api.deepl.com/v2/translate"
MAX_TEXTS_PER_REQUEST = 50

# ===== Phase 3: DeepSeek 短候选生成 =====
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
CANDIDATES_ENABLED = os.getenv("CANDIDATES_ENABLED", "1") == "1"
CANDIDATES_PER_TEXT = max(1, int(os.getenv("CANDIDATES_PER_TEXT", "2")))

# Maps the language codes / names used by the repo to DeepL codes.
LANG_MAP = {
    "en": "EN", "english": "EN",
    "zh": "ZH", "zh-cn": "ZH", "zh-hans": "ZH", "chinese": "ZH",
    "zh-tw": "ZH", "zh-hant": "ZH",
    "de": "DE", "german": "DE",
    "fr": "FR", "french": "FR",
    "es": "ES", "spanish": "ES",
    "it": "IT", "italian": "IT",
    "ja": "JA", "japanese": "JA",
    "ko": "KO", "korean": "KO",
    "pt": "PT-BR", "portuguese": "PT-BR",
    "ru": "RU", "russian": "RU",
    "ar": "AR", "arabic": "AR",
    "nl": "NL", "dutch": "NL",
    "pl": "PL", "polish": "PL",
    "tr": "TR", "turkish": "TR",
    "cs": "CS", "czech": "CS",
    "da": "DA", "danish": "DA",
    "fi": "FI", "finnish": "FI",
    "hu": "HU", "hungarian": "HU",
    "id": "ID", "indonesian": "ID",
    "nb": "NB", "norwegian": "NB",
    "ro": "RO", "romanian": "RO",
    "sv": "SV", "swedish": "SV",
    "uk": "UK", "ukrainian": "UK",
}

EMPTY_PLACEHOLDER = "."

# 短语间圆点分隔符（参照设计稿：圆点左右各一个英文空格，而非逗号）
PHRASE_JOINER = " \u00b7 "  # " · " middle dot
# 圆点拼接时被替代的相邻连接标点（原文逗号不应与圆点并存：「A, · B」→「A · B」）
_PHRASE_SEP_PUNCT = "，,；;、"


def _has_cjk(s: str) -> bool:
    """字符串是否含 CJK 统一汉字或日文假名（用于判定并列实词短语）。"""
    if not s:
        return False
    for ch in s:
        cp = ord(ch)
        if 0x4E00 <= cp <= 0x9FFF or 0x3040 <= cp <= 0x30FF:
            return True
    return False


def to_deepl_lang(code: str) -> str:
    key = (code or "").strip().lower()
    return LANG_MAP.get(key, code.strip().upper())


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


class DeepSeekCandidateGenerator:
    """Phase 3: 为 DeepL 标准译文补充更短的同义候选，供渲染器选最大字号。

    DeepL 仍产标准译文（候选列表第 0 个），DeepSeek 只补充更短变体；
    DeepSeek 失败时退化为仅标准译文，不影响主流程。
    """

    def __init__(self):
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        self.timeout = float(os.getenv("DEEPSEEK_TIMEOUT", "30"))
        self.max_retries = int(os.getenv("DEEPSEEK_MAX_RETRIES", "2"))
        self.enabled = bool(self.api_key) and CANDIDATES_ENABLED
        print(f"[candidates] DeepSeek enabled={self.enabled} model={DEEPSEEK_MODEL} base={DEEPSEEK_BASE_URL}",
              flush=True)

    @staticmethod
    def _box_wh(box):
        try:
            import numpy as np
            pts = np.array(box, dtype=float)
            if pts.size == 0:
                return None
            return (round(float(pts[:, 0].max() - pts[:, 0].min())),
                    round(float(pts[:, 1].max() - pts[:, 1].min())))
        except Exception:
            return None

    @staticmethod
    def _parse(content, standard, n):
        import json as _json
        try:
            s, e = content.find("["), content.rfind("]")
            arr = _json.loads(content[s:e + 1]) if (s >= 0 and e > s) else _json.loads(content)
            if not isinstance(arr, list):
                arr = [str(arr)]
        except Exception:
            return [standard]
        out, seen, std_len = [], {standard}, len(standard)
        for x in arr:
            t = str(x).strip().strip('"').strip()
            if not t or t in seen:
                continue
            if len(t) <= std_len + 2:   # 只保留不比标准长太多的候选
                out.append(t)
                seen.add(t)
            if len(out) >= n:
                break
        return [standard] + out

    @staticmethod
    def _keep_space_boundary(cands, standard):
        """标准译文带短语分隔标记（空格 / 圆点 · / •）时，只保留也带同类分隔、
        且不引入逗号/分号/顿号等连接标点的候选。

        避免 DeepSeek 把 "A · B" / "A B" 改写成从句 "A, B"，破坏短语结构。
        句点（缩写 Perf.）和连字符（Next-Gen）不在此列。
        """
        SEP = {" ", "\u00b7", "\u2022", "\u30fb"}  # 空格 · • ・
        std_seps = SEP & set(standard)
        if not std_seps:
            return cands
        BAD_JOINER = {",", "，", ";", "；", "、"}
        std_bad = BAD_JOINER & set(standard)
        kept = []
        for c in cands:
            if not (std_seps & set(c)):   # 候选必须含标准里有的分隔标记
                continue
            if (BAD_JOINER & set(c)) - std_bad:
                continue
            kept.append(c)
        return kept if kept else [standard]

    def generate(self, src, standard, src_lang, tgt_lang, box):
        if not self.enabled or not standard.strip():
            return [standard]
        n = CANDIDATES_PER_TEXT
        wh = self._box_wh(box)
        sys_p = ("你是翻译压缩助手。给定原文、标准译文和目标语言，生成更短的同义译文："
                 "语义一致、语法通顺、比标准译文短，适合有限空间内排版。")
        box_info = f"可用排版框：宽 {wh[0]}px，高 {wh[1]}px。\n" if wh else ""
        user_p = (f"原文（{src_lang}）：{src}\n"
                  f"标准译文（{tgt_lang}）：{standard}\n{box_info}"
                  f"请生成 {n} 个更短的候选译文。只输出 JSON 数组，如 [\"...\", \"...\"]，不要任何解释。")
        last = None
        for attempt in range(1, self.max_retries + 1):
            try:
                r = requests.post(
                    f"{DEEPSEEK_BASE_URL}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}",
                             "Content-Type": "application/json"},
                    json={"model": DEEPSEEK_MODEL, "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": user_p}],
                        "temperature": 0.7, "max_tokens": 300},
                    timeout=self.timeout)
                if r.status_code == 200:
                    content = r.json()["choices"][0]["message"]["content"].strip()
                    return self._keep_space_boundary(self._parse(content, standard, n), standard)
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"HTTP {r.status_code}"; time.sleep(1.5 * attempt); continue
                last = f"HTTP {r.status_code}: {r.text[:120]}"; break
            except requests.RequestException as exc:
                last = str(exc); time.sleep(1.5 * attempt)
        print(f"[candidates] DeepSeek fallback (src={src[:30]!r}): {last}", flush=True)
        return self._keep_space_boundary([standard], standard)


class DeepLWorker(BaseWorker):
    def __init__(self):
        self.api_key = os.getenv("DEEPL_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("DEEPL_API_KEY is not set")
        self.endpoint = (
            DEEPL_ENDPOINT_FREE if self.api_key.endswith(":fx") else DEEPL_ENDPOINT_PRO
        )
        self.timeout = float(os.getenv("DEEPL_TIMEOUT", "60"))
        self.max_retries = int(os.getenv("DEEPL_MAX_RETRIES", "3"))
        print(f"[api-translator] endpoint={self.endpoint}")

    def validate_input(self, input_data: Dict[str, Any]) -> bool:
        return (
            isinstance(input_data.get("texts"), list)
            and isinstance(input_data.get("src_lang"), str)
            and isinstance(input_data.get("tgt_lang"), str)
            and all(isinstance(t, str) for t in input_data["texts"])
        )

    def validate_output(self, output_data: Dict[str, Any]) -> bool:
        return (
            "translations" in output_data
            and isinstance(output_data["translations"], list)
            and isinstance(output_data.get("unfiltered_translations"), list)
        )

    def _request_batch(self, texts: List[str], src_lang: str, tgt_lang: str) -> List[str]:
        # 注意：DeepL Free API 已不支持 preserve_formatting，传该参数会 400，故省略。
        payload = {
            "text": texts,
            "target_lang": to_deepl_lang(tgt_lang),
        }
        # Let DeepL auto-detect the source language unless explicitly given.
        if src_lang and src_lang.strip().lower() not in ("", "auto"):
            payload["source_lang"] = to_deepl_lang(src_lang)

        headers = {
            "Authorization": f"DeepL-Auth-Key {self.api_key}",
            "Content-Type": "application/json",
        }

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(
                    self.endpoint, json=payload, headers=headers, timeout=self.timeout
                )
                if resp.status_code == 200:
                    return [t.get("text", "") for t in resp.json().get("translations", [])]
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    time.sleep(2 * attempt)
                    continue
                raise RuntimeError(f"DeepL HTTP {resp.status_code}: {resp.text[:400]}")
            except requests.RequestException as exc:
                last_error = str(exc)
                time.sleep(2 * attempt)

        raise RuntimeError(f"DeepL request failed after {self.max_retries} attempts: {last_error}")

    # zh/ja 源文本：空格是设计师加的短语分隔符，必须拆分分译再拼回；
    # 并列 CJK 实词短语间用「 · 」圆点分隔（参照设计稿），数字/句中成分保持空格。
    _SPLIT_SRC_LANGS = {"zh", "ja"}

    def _generate(self, texts: List[str], src_lang: str, tgt_lang: str) -> Dict[str, List[str]]:
        if not texts:
            return {"translations": [], "unfiltered_translations": []}

        do_split = (src_lang or "").strip().lower() in self._SPLIT_SRC_LANGS

        # 计划：每条原文 -> (原文, chunks, 是否需拼回)。zh/ja 带空格的拆成多个 chunk。
        plan = []  # [(original, chunks, needs_join)]
        flat: List[str] = []
        for t in texts:
            if do_split and " " in t.strip():
                chunks = [c for c in t.split(" ") if c != ""]
                if len(chunks) >= 2:
                    plan.append((t, chunks, True))
                    flat.extend(chunks)
                    continue
            plan.append((t, [t], False))
            flat.append(t)

        # DeepL rejects empty inputs; swap them for a placeholder and restore later.
        send_texts = [t if t.strip() else EMPTY_PLACEHOLDER for t in flat]
        hyps: List[str] = []
        for i in range(0, len(send_texts), MAX_TEXTS_PER_REQUEST):
            hyps.extend(
                self._request_batch(
                    send_texts[i:i + MAX_TEXTS_PER_REQUEST], src_lang, tgt_lang
                )
            )

        if len(hyps) != len(flat):
            raise RuntimeError(f"DeepL returned {len(hyps)} translations for {len(flat)} inputs")

        translations: List[str] = []
        unfiltered: List[str] = []
        hi = 0
        for original, chunks, needs_join in plan:
            seg = hyps[hi:hi + len(chunks)]
            hi += len(chunks)
            if needs_join:
                seg_f = []
                for c, s in zip(chunks, seg):
                    sf = s
                    if "-" not in c and "–" not in c:
                        sf = sf.replace("-", " ")
                    seg_f.append(sf.strip())
                # 并列 CJK 实词短语之间用「 · 」分隔（参照设计稿圆点），
                # 数字/符号/句中字母缩写（120%、NTC 等）保持空格，避免误点缀。
                pairs = [(c, x) for c, x in zip(chunks, seg_f) if x]
                joined = pairs[0][1] if pairs else ""
                for idx in range(1, len(pairs)):
                    if _has_cjk(pairs[idx - 1][0]) and _has_cjk(pairs[idx][0]):
                        sep = PHRASE_JOINER
                        # 圆点已承担短语分隔，剥掉相邻的逗号/顿号等连接标点，
                        # 避免原文标点残留导致「A, · B」逗号与圆点并存。
                        joined = joined.rstrip(" " + _PHRASE_SEP_PUNCT)
                        cur = pairs[idx][1].lstrip(" " + _PHRASE_SEP_PUNCT)
                    else:
                        sep = " "
                        cur = pairs[idx][1]
                    joined += sep + cur
                if joined and joined.endswith(".") and not original.rstrip().endswith("."):
                    joined = joined.rstrip(".")
                translations.append(joined)
                unfiltered.append(" ".join(seg))
            else:
                src, hyp = original, seg[0]
                hyp_f = hyp
                if not src.strip():
                    hyp_f = ""
                else:
                    if "-" not in src and "–" not in src:
                        hyp_f = hyp_f.replace("-", " ")
                    if hyp_f and hyp_f.endswith(".") and not src.rstrip().endswith("."):
                        hyp_f = hyp_f.rstrip(".")
                translations.append(hyp_f)
                unfiltered.append(hyp)

        return {"translations": translations, "unfiltered_translations": unfiltered}

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.validate_input(input_data):
            raise ValueError("Invalid input format")
        result = self._generate(
            input_data["texts"], input_data["src_lang"], input_data["tgt_lang"]
        )
        if not self.validate_output(result):
            raise ValueError("Invalid output format")
        return result


app = FastAPI(title="DeepL API Translation Worker")
worker = DeepLWorker()
cand_gen = DeepSeekCandidateGenerator()


@app.post("/translate")
async def translate_endpoint(
    texts_json: str = Form(...),
    src_lang: str = Form(...),
    tgt_lang: str = Form(...),
):
    try:
        result = worker.process(
            {"texts": json.loads(texts_json), "src_lang": src_lang, "tgt_lang": tgt_lang}
        )
        return JSONResponse(content=result)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.post("/multimodal_translate")
async def multimodal_translate_endpoint(
    texts_json: str = Form(...),
    src_lang: str = Form(...),
    tgt_lang: str = Form(...),
    file: UploadFile = File(None),
    boxes_json: str = Form(None),
):
    try:
        texts = json.loads(texts_json)
        result = worker.process(
            {"texts": texts, "src_lang": src_lang, "tgt_lang": tgt_lang}
        )
        # Phase 3: 为每个文本生成短候选。无 key / 无 boxes 时退化为单元素候选，
        # 渲染器层拿到单元素即走原逻辑，完全向后兼容。
        if cand_gen.enabled and boxes_json:
            try:
                boxes = json.loads(boxes_json)
                if not isinstance(boxes, list):
                    boxes = []
            except Exception:
                boxes = []
            cands = []
            for i, (src, std) in enumerate(zip(texts, result["translations"])):
                box = boxes[i] if i < len(boxes) else None
                cands.append(cand_gen.generate(src, std, src_lang, tgt_lang, box))
            result["candidates"] = cands
        else:
            result["candidates"] = [[t] for t in result["translations"]]
        return JSONResponse(content=result)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.get("/health")
async def health():
    return {"status": "healthy", "backend": "deepl", "endpoint": worker.endpoint}


if __name__ == "__main__":
    host = os.getenv("WORKER_HOST", "0.0.0.0")
    port = int(os.getenv("WORKER_PORT", "8004"))
    uvicorn.run(app, host=host, port=port, reload=False, log_level="info")
