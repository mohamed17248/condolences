"""

The Burn Record
Made by Ahmed sultan & Mohamed abbas & Eyad elbanna (queriesonhold/egobreaking & mohamed17248 & ODY)
Run:    streamlit run app.py
Data:   FIRMS archive downloads (https://firms.modaps.eosdis.nasa.gov/download/)
        saved in ./data/<country>.csv or ./data/<country>.parquet
        
"""

from __future__ import annotations

import calendar
import hashlib
import inspect
import io
import json
import re
import tempfile
import unicodedata
import zipfile
from datetime import date
from html import escape
from itertools import combinations
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shapely
import streamlit as st
from folium.plugins import Draw
from matplotlib import colormaps, colors
from shapely import wkt as shapely_wkt
from shapely.geometry import Point, Polygon, box, mapping, shape
from shapely.ops import unary_union
from streamlit_folium import st_folium

st.set_page_config(
    page_title="The Burn Record",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Multilingual interface (fast concurrent batch translation + persistent cache).
# Text is translated at the Streamlit output layer while preserving underlying
# option values so application logic (if layer == "Points", etc.) never breaks.
# -----------------------------------------------------------------------------
import atexit
import html as _html
import threading
import time as _time
from concurrent.futures import ThreadPoolExecutor, as_completed

LANGUAGES = {
    "English": "en",
    "中文 (Chinese)": "zh-CN",
    "Español (Spanish)": "es",
    "العربية (Arabic)": "ar",
    "Français (French)": "fr",
    "Deutsch (German)": "de",
    "Bahasa Indonesia": "id",
    "हिन्दी (Hindi)": "hi",
    "Português (Portuguese)": "pt",
}

# MyMemory only accepts region-qualified codes (e.g. "es-ES"), and its source
# must be "en-US"/"en-GB" (plain "en" raises LanguageNotSupportedException).
_MYMEMORY_SOURCE = "en-US"
_MYMEMORY_LANG_MAP = {
    "zh-CN": "zh-CN",
    "zh-Hans": "zh-CN",
    "es": "es-ES",
    "ar": "ar-SA",
    "fr": "fr-FR",
    "de": "de-DE",
    "id": "id-ID",
    "hi": "hi-IN",
    "pt": "pt-PT",
}

_LANGUAGE_NAME_FALLBACKS = {
    "zh-CN": ("zh-CN", "zh-Hans", "chinese (simplified)", "chinese"),
    "es": ("es", "spanish"),
    "ar": ("ar", "arabic"),
    "fr": ("fr", "french"),
    "de": ("de", "german"),
    "id": ("id", "indonesian"),
    "hi": ("hi", "hindi"),
    "pt": ("pt", "portuguese"),
}

# Right-to-left languages: content, sidebar text and widgets flip; the sidebar itself, maps,
# charts, sliders, tables and code stay left-to-right so they keep working.
_RTL_LANGUAGES = {"ar"}
_RTL_CSS = """<style>
[data-testid="stMain"], [data-testid="stSidebarContent"] {
  direction: rtl;
  text-align: right;
}
[data-testid="stPlotlyChart"], [data-testid="stIFrame"], iframe, .folium-map,
[data-testid="stDataFrame"], [data-testid="stTable"], [data-testid="stSlider"],
[data-baseweb="slider"], input[type="number"], pre, code, .stCodeBlock {
  direction: ltr;
  text-align: left;
}
/* Sidebar pinned to the right edge, below Streamlit's top bar (desktop only; phones keep the
   default overlay). Fixed positioning does not depend on Streamlit's page container. */
@media (min-width: 641px) {
  [data-testid="stSidebar"] {
    position: fixed !important;
    top: 3.75rem !important;
    bottom: 0 !important;
    right: 0 !important;
    left: auto !important;
    height: calc(100vh - 3.75rem) !important;
    width: 21rem !important;
    min-width: 21rem !important;
    max-width: 21rem !important;
    border-right: none !important;
    border-left: 1px solid var(--line) !important;
    z-index: 999991 !important;
  }
  [data-testid="stSidebar"][aria-expanded="false"] { display: none !important; }
  [data-testid="stSidebarResizeHandle"], [data-testid="stSidebarResizer"] { display: none !important; }
  /* Reserve the sidebar's width inside the page content so nothing sits underneath it. */
  body:has([data-testid="stSidebar"]:not([aria-expanded="false"])) [data-testid="stMainBlockContainer"],
  body:has([data-testid="stSidebar"]:not([aria-expanded="false"])) [data-testid="stMain"] .block-container {
    padding-right: calc(21rem + 1.5rem) !important;
  }
  [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] {
    left: auto !important;
    right: 9rem !important;
  }
}
.verdict {
  border-left: none;
  border-right: 1px solid var(--line-strong);
  padding: .15rem .95rem .2rem 0;
}
.verdict.low, .verdict.normal, .verdict.typical {border-right-color: #6892b5;}
.verdict.elevated, .verdict.more {border-right-color: #e0a938;}
.verdict.high, .verdict.much_more {border-right-color: #f06428;}
.verdict.less {border-right-color: #8976bd;}
.verdict.much_less {border-right-color: #6b57a6;}
.verdict.partial {border-right-color: #585c55;}
.fnote.regime, .fnote.clock, .fnote.record, .fnote.orbital {border-left-color: var(--line);}
.fnote.regime {border-right-color: var(--ember);}
.fnote.clock {border-right-color: var(--amber);}
.fnote.record {border-right-color: var(--slate);}
.fnote.orbital {border-right-color: var(--sage);}
</style>"""

_RAW_WARNING = st.warning
_RAW_ERROR = st.error

_DISK_CACHE_DIR = Path(__file__).resolve().parent / "data" / ".cache"
_DISK_CACHE_LOCK = threading.Lock()
_MEMORY_CACHE: dict[str, dict[str, str]] = {}
_DIRTY_LANGS: set[str] = set()
_FAILED_CACHE: dict[str, dict[str, float]] = {}
_RESOLVED_GOOGLE_TARGETS: dict[str, str] = {}
_RESOLVED_MYMEMORY_TARGETS: dict[str, str] = {}
_GOOGLE_COOLDOWN_UNTIL: float = 0.0
_FLUSH_TIMER: threading.Timer | None = None
_FLUSH_TIMER_LOCK = threading.Lock()
_FAILURE_RETRY_SECONDS = 90.0   # do not re-request a failed string for this long
_MAX_TRANSLATION_WORKERS = 1    # one request at a time: free endpoints block parallel bursts
_MIN_REQUEST_INTERVAL = 0.8     # seconds between any two outgoing translation requests
_MYMEMORY_COOLDOWN_UNTIL: float = 0.0
_BACKOFF = {"google": 60.0, "mymemory": 120.0}
_BACKOFF_MAX = 1800.0
_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST_AT: float = 0.0


def _throttle() -> None:
    """Space out outgoing requests so the free endpoints do not rate-limit us."""
    global _LAST_REQUEST_AT
    with _REQUEST_LOCK:
        wait = _MIN_REQUEST_INTERVAL - (_time.monotonic() - _LAST_REQUEST_AT)
        if wait > 0:
            _time.sleep(wait)
        _LAST_REQUEST_AT = _time.monotonic()


def _is_rate_limit(err: str) -> bool:
    low = err.lower()
    return "toomanyrequests" in low or "429" in low or "too many requests" in low


def _enter_cooldown(provider: str) -> None:
    """Exponential backoff: 60s, 120s, 240s ... (Google) after each consecutive block."""
    global _GOOGLE_COOLDOWN_UNTIL, _MYMEMORY_COOLDOWN_UNTIL
    delay = _BACKOFF[provider]
    until = _time.monotonic() + delay
    if provider == "google":
        _GOOGLE_COOLDOWN_UNTIL = until
    else:
        _MYMEMORY_COOLDOWN_UNTIL = until
    _BACKOFF[provider] = min(delay * 2, _BACKOFF_MAX)


def _leave_cooldown(provider: str) -> None:
    _BACKOFF[provider] = 60.0 if provider == "google" else 120.0


def _cooldown_message() -> str:
    now = _time.monotonic()
    wait = int(max(0.0, min(_GOOGLE_COOLDOWN_UNTIL, _MYMEMORY_COOLDOWN_UNTIL) - now))
    return (
        "The free translation services are rate-limiting this computer. "
        f"Translations already saved still work; new ones retry automatically in about {wait} seconds."
    )


def _providers_blocked() -> bool:
    now = _time.monotonic()
    return now < _GOOGLE_COOLDOWN_UNTIL and now < _MYMEMORY_COOLDOWN_UNTIL


def _resolve_google_target(target_language: str) -> str:
    if target_language in _RESOLVED_GOOGLE_TARGETS:
        return _RESOLVED_GOOGLE_TARGETS[target_language]
    resolved = target_language
    try:
        from deep_translator import GoogleTranslator
        supported = GoogleTranslator().get_supported_languages(as_dict=True)
        vals = set(supported.values())
        if target_language in vals:
            resolved = target_language
        else:
            for cand in _LANGUAGE_NAME_FALLBACKS.get(target_language, ()):
                if cand in vals:
                    resolved = cand
                    break
                if cand.lower() in supported:
                    resolved = supported[cand.lower()]
                    break
    except Exception:
        pass
    _RESOLVED_GOOGLE_TARGETS[target_language] = resolved
    return resolved


def _resolve_mymemory_target(target_language: str) -> str:
    if target_language in _RESOLVED_MYMEMORY_TARGETS:
        return _RESOLVED_MYMEMORY_TARGETS[target_language]
    base = _MYMEMORY_LANG_MAP.get(target_language, target_language)
    resolved = base
    try:
        from deep_translator import MyMemoryTranslator
        supported = MyMemoryTranslator(source=_MYMEMORY_SOURCE, target=base).get_supported_languages(as_dict=True)
        vals = set(supported.values())
        if base in vals:
            resolved = base
        elif target_language in vals:
            resolved = target_language
        else:
            for cand in _LANGUAGE_NAME_FALLBACKS.get(target_language, ()):
                if cand in vals:
                    resolved = cand
                    break
                if cand.lower() in supported:
                    resolved = supported[cand.lower()]
                    break
    except Exception:
        pass
    _RESOLVED_MYMEMORY_TARGETS[target_language] = resolved
    return resolved


def _current_language() -> str:
    selected = st.session_state.get("_burn_record_language", "English")
    return LANGUAGES.get(selected, "en")


def _load_lang_cache(target_language: str) -> dict[str, str]:
    if target_language in _MEMORY_CACHE:
        return _MEMORY_CACHE[target_language]
    with _DISK_CACHE_LOCK:
        if target_language in _MEMORY_CACHE:
            return _MEMORY_CACHE[target_language]
        cache_file = _DISK_CACHE_DIR / f"translations_{target_language}.json"
        data: dict[str, str] = {}
        if cache_file.exists():
            try:
                loaded = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = {
                        str(k): str(v)
                        for k, v in loaded.items()
                        if isinstance(v, str) and v.strip() and v.strip() != str(k).strip()
                    }
            except Exception:
                data = {}
        _MEMORY_CACHE[target_language] = data
        return data


def _flush_translation_caches() -> None:
    global _FLUSH_TIMER
    with _FLUSH_TIMER_LOCK:
        if _FLUSH_TIMER is not None:
            _FLUSH_TIMER.cancel()
            _FLUSH_TIMER = None
    if not _DIRTY_LANGS:
        return
    with _DISK_CACHE_LOCK:
        langs = list(_DIRTY_LANGS)
        _DIRTY_LANGS.clear()
        try:
            _DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        except Exception:
            return
        for lang in langs:
            data = dict(_MEMORY_CACHE.get(lang) or {})
            if not data:
                continue
            cache_file = _DISK_CACHE_DIR / f"translations_{lang}.json"
            tmp_file = _DISK_CACHE_DIR / f"translations_{lang}.tmp"
            try:
                tmp_file.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                tmp_file.replace(cache_file)
            except Exception:
                pass


def _mark_cache_dirty(target_language: str) -> None:
    global _FLUSH_TIMER
    _DIRTY_LANGS.add(target_language)
    with _FLUSH_TIMER_LOCK:
        if _FLUSH_TIMER is None or not _FLUSH_TIMER.is_alive():
            _FLUSH_TIMER = threading.Timer(1.5, _flush_translation_caches)
            _FLUSH_TIMER.daemon = True
            _FLUSH_TIMER.start()


atexit.register(_flush_translation_caches)


def _should_skip_translation(text: str) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) <= 1:
        return True
    if not re.search(r"[A-Za-z]", stripped):
        return True
    if re.fullmatch(r"[\d\s.,:%+\-×/°()\[\]–—·•●]+", stripped):
        return True
    return False


def _record_translation_error(message: str | None) -> None:
    if message:
        st.session_state["_burn_translation_error"] = message


def _is_recent_failure(text: str, target_language: str) -> bool:
    lang_failures = _FAILED_CACHE.get(target_language)
    if not lang_failures:
        return False
    ts = lang_failures.get(text)
    if ts is None:
        return False
    if (_time.monotonic() - ts) < _FAILURE_RETRY_SECONDS:
        return True
    lang_failures.pop(text, None)
    return False


def _mark_failures(texts: list[str], target_language: str) -> None:
    if not texts:
        return
    now = _time.monotonic()
    lang_failures = _FAILED_CACHE.setdefault(target_language, {})
    for t in texts:
        lang_failures[t] = now


def _translate_single_provider(text: str, target_language: str) -> tuple[str | None, str | None]:
    """Translate one string via GoogleTranslator with automatic MyMemory fallback."""
    now = _time.monotonic()
    google_err = None
    if now >= _GOOGLE_COOLDOWN_UNTIL:
        try:
            from deep_translator import GoogleTranslator
            g_target = _resolve_google_target(target_language)
            _throttle()
            tr = GoogleTranslator(source="en", target=g_target).translate(text)
            if tr and tr.strip() and tr.strip().lower() != text.strip().lower():
                _leave_cooldown("google")
                return _html.unescape(tr), None
            google_err = "GoogleTranslator returned unchanged text."
        except Exception as exc:
            google_err = f"GoogleTranslator: {type(exc).__name__}: {str(exc)[:180]}"
            if _is_rate_limit(google_err):
                _enter_cooldown("google")

    # Fallback: MyMemoryTranslator (separate quota from Google)
    mm_err = None
    if _time.monotonic() >= _MYMEMORY_COOLDOWN_UNTIL and len(text) <= 490:
        try:
            from deep_translator import MyMemoryTranslator
            mm_target = _resolve_mymemory_target(target_language)
            _throttle()
            tr_mm = MyMemoryTranslator(source=_MYMEMORY_SOURCE, target=mm_target).translate(text)
            if tr_mm and "MYMEMORY WARNING" in tr_mm.upper():
                mm_err = "MyMemoryTranslator: daily free quota used up."
                _enter_cooldown("mymemory")
            elif tr_mm and tr_mm.strip() and tr_mm.strip().lower() != text.strip().lower():
                _leave_cooldown("mymemory")
                return _html.unescape(tr_mm), None
        except Exception as exc:
            mm_err = f"MyMemoryTranslator: {type(exc).__name__}: {str(exc)[:180]}"
            if _is_rate_limit(mm_err):
                _enter_cooldown("mymemory")

    if _providers_blocked():
        return None, _cooldown_message()
    if google_err or mm_err:
        return None, f"{google_err or ''} | {mm_err or ''}".strip(" |")
    return None, "Translation service returned unchanged English text."


def _translate_google_chunk(chunk: list[tuple[int, str]], target_language: str) -> tuple[dict[str, str], str | None]:
    """Translate a multi-string chunk using CJK-safe numeric markers."""
    if not chunk:
        return {}, None
    if _time.monotonic() < _GOOGLE_COOLDOWN_UNTIL:
        return {}, None
    if len(chunk) == 1:
        tr_one, err_one = _translate_single_provider(chunk[0][1], target_language)
        return ({chunk[0][1]: tr_one} if tr_one else {}), err_one

    try:
        from deep_translator import GoogleTranslator
        g_target = _resolve_google_target(target_language)
        # Use ###<id>### markers (immune to CJK full-width bracket conversion like 【【S1】】)
        sep_re = re.compile(r"\s*#{2,4}\s*(\d+)\s*#{2,4}\s*")
        payload = "".join(
            (f"\n###{idx}###\n" if pos > 0 else "") + item
            for pos, (idx, item) in enumerate(chunk)
        )
        _throttle()
        block_tr = GoogleTranslator(source="en", target=g_target).translate(payload)
        _leave_cooldown("google")
        tokens = sep_re.split(block_tr or "")
        out: dict[str, str] = {}
        if len(tokens) == 2 * len(chunk) - 1:
            first_tr = _html.unescape(tokens[0].strip())
            if first_tr and first_tr.lower() != chunk[0][1].strip().lower():
                out[chunk[0][1]] = first_tr
            for pair_i in range(1, len(chunk)):
                exp_id = str(chunk[pair_i][0])
                got_id = tokens[2 * pair_i - 1].strip()
                seg_tr = _html.unescape(tokens[2 * pair_i].strip())
                orig_s = chunk[pair_i][1]
                if got_id == exp_id and seg_tr and seg_tr.lower() != orig_s.strip().lower():
                    out[orig_s] = seg_tr
        return out, None
    except Exception as exc:
        err = f"GoogleTranslator batch: {type(exc).__name__}: {str(exc)[:180]}"
        if _is_rate_limit(err):
            _enter_cooldown("google")
        return {}, err


def _translate_many_online(texts: list[str], target_language: str) -> tuple[dict[str, str], str | None]:
    """Translate uncached strings using batched Google requests + resilient per-item fallback."""
    if not texts or target_language == "en":
        return {}, None

    pending = [t for t in texts if not _is_recent_failure(t, target_language)]
    if not pending:
        return {}, None
    if _providers_blocked():
        return {}, _cooldown_message()

    results: dict[str, str] = {}
    last_err: str | None = None
    now = _time.monotonic()

    # Fast path 1: pack strings into ~2,200-char chunks so Google never truncates or throttles
    if len(pending) > 1 and now >= _GOOGLE_COOLDOWN_UNTIL:
        chunks: list[list[tuple[int, str]]] = []
        cur: list[tuple[int, str]] = []
        cur_len = 0
        for idx, item in enumerate(pending):
            add_len = len(item) + 12
            if cur and cur_len + add_len > 2200:
                chunks.append(cur)
                cur = [(idx, item)]
                cur_len = len(item)
            else:
                cur.append((idx, item))
                cur_len += add_len
        if cur:
            chunks.append(cur)

        workers = min(_MAX_TRANSLATION_WORKERS, len(chunks))
        if workers <= 1:
            for ch in chunks:
                part_map, err = _translate_google_chunk(ch, target_language)
                results.update(part_map)
                if err:
                    last_err = err
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_translate_google_chunk, ch, target_language) for ch in chunks]
                for fut in as_completed(futs):
                    part_map, err = fut.result()
                    results.update(part_map)
                    if err:
                        last_err = err

    # Fast path 2: concurrently translate any remaining misses (Google single / MyMemory)
    misses = [item for item in pending if item not in results]
    if misses and _providers_blocked():
        last_err = _cooldown_message()
        misses = []
    if misses:
        workers = min(_MAX_TRANSLATION_WORKERS, len(misses))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_to_item = {
                pool.submit(_translate_single_provider, item, target_language): item
                for item in misses
            }
            for fut in as_completed(fut_to_item):
                item = fut_to_item[fut]
                tr_one, err_one = fut.result()
                if tr_one:
                    results[item] = tr_one
                elif err_one:
                    last_err = err_one

    still_failed = [item for item in pending if item not in results]
    if still_failed:
        _mark_failures(still_failed, target_language)

    return results, (None if results else last_err)


# --- Offline translation (Argos Translate): no network, no rate limits -------------
# Install once with:  python install_argos_models.py
_ARGOS_CODE_MAP = {"zh-CN": "zh", "zh-Hans": "zh"}
_ARGOS_LOCK = threading.Lock()
_ARGOS_TRANSLATIONS: dict[str, object] = {}
_ARGOS_MISSING_UNTIL: dict[str, float] = {}


def _argos_translation(target_language: str):
    """Return the installed English->target Argos translation, or None."""
    cached = _ARGOS_TRANSLATIONS.get(target_language)
    if cached is not None:
        return cached
    if _time.monotonic() < _ARGOS_MISSING_UNTIL.get(target_language, 0.0):
        return None
    with _ARGOS_LOCK:
        cached = _ARGOS_TRANSLATIONS.get(target_language)
        if cached is not None:
            return cached
        translation = None
        try:
            import argostranslate.translate as _argos_translate_mod
            code = _ARGOS_CODE_MAP.get(target_language, target_language.split("-")[0])
            installed = _argos_translate_mod.get_installed_languages()
            src = next((l for l in installed if l.code == "en"), None)
            dst = next((l for l in installed if l.code == code), None)
            translation = src.get_translation(dst) if src and dst else None
        except Exception:
            translation = None
        if translation is None:
            # Re-check in 30s so models installed while the app runs are picked up.
            _ARGOS_MISSING_UNTIL[target_language] = _time.monotonic() + 30.0
            return None
        _ARGOS_TRANSLATIONS[target_language] = translation
        return translation


def _translate_many_uncached(texts: list[str], target_language: str) -> tuple[dict[str, str], str | None]:
    """Offline Argos translation first; online services only if no model is installed."""
    if not texts or target_language == "en":
        return {}, None
    translation = _argos_translation(target_language)
    if translation is None:
        return _translate_many_online(texts, target_language)
    results: dict[str, str] = {}
    with _ARGOS_LOCK:  # the model is not guaranteed thread-safe
        for text in texts:
            try:
                out = (translation.translate(text) or "").strip()
            except Exception:
                continue
            if out:
                results[text] = out
    if results:
        return results, None
    return {}, "Offline translation (Argos) returned no output."


def _translate_cached(text: str, target_language: str) -> tuple[str, str | None]:
    """Translate a single string using in-memory + disk cache."""
    if not text or target_language == "en" or _should_skip_translation(text):
        return text, None

    cache = _load_lang_cache(target_language)
    if text in cache:
        return cache[text], None

    translated_map, err = _translate_many_uncached([text], target_language)
    if text in translated_map:
        cache[text] = translated_map[text]
        _mark_cache_dirty(target_language)
        return translated_map[text], None
    return text, err


def _translate_text(text: str) -> str:
    target_language = _current_language()
    if not isinstance(text, str) or target_language == "en" or _should_skip_translation(text):
        return text
    translated, err = _translate_cached(text, target_language)
    if err:
        _record_translation_error(err)
        return text
    return translated


def _translate_visible_parts(parts: list[str], target_language: str) -> list[str]:
    """Translate visible HTML text fragments using cache first, then batching uncached misses."""
    if not parts or target_language == "en":
        return parts

    cache = _load_lang_cache(target_language)
    output = list(parts)
    uncached_unique: list[str] = []
    seen_uncached: set[str] = set()

    for idx, part in enumerate(parts):
        if _should_skip_translation(part):
            continue
        if part in cache:
            output[idx] = cache[part]
        elif part not in seen_uncached:
            seen_uncached.add(part)
            uncached_unique.append(part)

    if not uncached_unique:
        return output

    translated_map, err = _translate_many_uncached(uncached_unique, target_language)
    if translated_map:
        cache.update(translated_map)
        _mark_cache_dirty(target_language)
        st.session_state.pop("_burn_translation_error", None)
    if err:
        _record_translation_error(err)

    for idx, part in enumerate(parts):
        if part in cache:
            output[idx] = cache[part]
    return output


_MARKUP_TOKEN_RE = re.compile(
    r"<(?P<tag>style|script|pre|code)\b[^>]*>.*?</(?P=tag)\s*>|<[^>]+>",
    re.I | re.S,
)


def _translate_markup(value):
    """Translate visible text only; leave HTML tags, attributes, and code intact."""
    target_language = _current_language()
    if not isinstance(value, str) or target_language == "en" or not value.strip():
        return value

    if "<" not in value and ">" not in value:
        leading = value[: len(value) - len(value.lstrip())]
        trailing = value[len(value.rstrip()) :]
        core = value.strip()
        return leading + _translate_text(core) + trailing

    # Tokenize into: protected blocks (style/script/pre/code), tags, and visible text.
    # Protected blocks and tags are never sent to the translator, and no placeholder
    # words are used, so styling can never be altered by translation.
    pieces = []
    position = 0
    for match in _MARKUP_TOKEN_RE.finditer(value):
        if match.start() > position:
            pieces.append(value[position : match.start()])
        pieces.append(match.group(0))
        position = match.end()
    if position < len(value):
        pieces.append(value[position:])

    visible_indexes = []
    visible_parts = []
    for index, piece in enumerate(pieces):
        if piece and not (piece.startswith("<") and piece.endswith(">")) and piece.strip():
            leading = piece[: len(piece) - len(piece.lstrip())]
            trailing = piece[len(piece.rstrip()) :]
            core = piece.strip()
            visible_indexes.append(index)
            visible_parts.append((leading, core, trailing))

    translated_cores = _translate_visible_parts(
        [item[1] for item in visible_parts], target_language
    )
    for index, (leading, _core, trailing), translated in zip(
        visible_indexes, visible_parts, translated_cores
    ):
        safe_translated = translated.replace("<", "&lt;").replace(">", "&gt;")
        # A blank line would end a Markdown HTML block and break the layout.
        safe_translated = re.sub(r"\n\s*\n+", "\n", safe_translated)
        pieces[index] = leading + safe_translated + trailing

    return "".join(pieces)


def _translate_plotly_figure(fig):
    """Translate chart titles, axis titles, annotations, and trace names in one batch."""
    target_language = _current_language()
    if target_language == "en":
        return fig
    try:
        layout = fig.layout
        targets: list[tuple[object, str, str]] = []

        if getattr(layout, "title", None) is not None and isinstance(layout.title.text, str):
            targets.append((layout.title, "text", layout.title.text))
        for key in ("xaxis", "yaxis", "xaxis2", "yaxis2", "legend"):
            obj = getattr(layout, key, None)
            if obj is not None and getattr(obj, "title", None) is not None:
                title = getattr(obj.title, "text", None)
                if isinstance(title, str):
                    targets.append((obj.title, "text", title))
        for annotation in getattr(layout, "annotations", None) or ():
            if isinstance(getattr(annotation, "text", None), str):
                targets.append((annotation, "text", annotation.text))
        for trace in getattr(fig, "data", ()):
            if isinstance(getattr(trace, "name", None), str):
                targets.append((trace, "name", trace.name))

        if targets:
            plain_texts = [t[2] for t in targets if "<" not in t[2] and ">" not in t[2]]
            if plain_texts:
                _translate_visible_parts(plain_texts, target_language)
            for obj, attr, raw_val in targets:
                setattr(obj, attr, _translate_markup(raw_val))
    except Exception:
        pass
    return fig


def _warmup_language_cache(target_language: str) -> None:
    """Pre-translate static navigation, widget options, and common UI labels in one fast batch."""
    if not target_language or target_language == "en":
        return
    warm_key = f"_burn_warmed_{target_language}"
    if st.session_state.get(warm_key):
        return
    if _providers_blocked() and _argos_translation(target_language) is None:
        _record_translation_error(_cooldown_message())
        return

    static_phrases = [
        # Sidebar & navigation
        "Region", "Area of interest", "Period", "Map display", "Data cleaning",
        "Whole region", "Draw on map", "Coordinates", "Shape", "Bounding box", "Point and radius",
        "South latitude", "North latitude", "West longitude", "East longitude",
        "Latitude", "Longitude", "Radius (km)", "Clear drawn area", "← All countries",
        "Type any country or territory…", "Choose the language for the interface.",
        "Map layer", "Base map", "Points", "Density grid", "Change vs baseline", "Day vs night (solar)",
        "Dark", "Light", "Streets", "Satellite", "Blank (offline)",
        "Quality and harmonization", "Drop low-confidence detections", "Vegetation fires only",
        "VIIRS satellites", "SNPP only", "All, normalized per satellite",
        "MODIS to VIIRS scaling", "Single factor", "By calendar month",
        "Min. detections per overlap month", "Calibrate MODIS→VIIRS through year",
        # Main sections & sub-tabs
        "Overview", "Year by year", "Patterns", "Timelapse", "Compare", "Forecast",
        "Analysis & Insights", "Method & data", "Help", "FAQ", "Video guide", "Contact us", "Glossary",
        "Calendar & clock", "Trends & pacing", "Fire Events", "Hotspot Persistence",
        "Season Timing", "Intensity (FRP)", "Forecast Scorecard",
        "Early Warning Center", "Critical Periods Explorer", "Sensor Reliability", "Response Briefing",
        "Recent activity & sources", "Harmonization", "Data",
        # Landing & common headers/metrics
        "Choose a country on the map, or jump straight in.",
        "Pick a country on the map, or jump straight in:",
        "The Burn Record", "How to read this page", "Every year at a glance", "Field notes",
        "Hotspots detected", "Peak month", "Annual trend", "More numbers",
        "Harmonized total", "Latest data", "Total FRP", "Peak detection",
        "When this area usually burns", "Year on the map", "All years", "Months on the map",
        "Peak season", "Quieter", "Heavier",
        "Quieter than usual for this time of year.", "About normal for this time of year.",
        "Busier than usual for this time of year.", "Unusually busy for this time of year.",
        "Below normal", "Normal range", "Above normal", "Unusually high",
        "Much heavier", "Heavier than usual", "Typical year", "Quieter than usual",
        "Much quieter", "Partial record",
        # Upload Custom AOI, Carbon & Smoke, Printable Situation Report
        "Upload file", "Upload AOI boundary", "Feature to inspect", "All features merged",
        "Point/line buffer (km)",
        "Carbon & Smoke", "Fuel biome preset", "Effective overpass duration (hours)",
        "Combustion conversion factor",
        "Savanna & Grassland", "Agricultural Residue", "Tropical & Subtropical Forest",
        "Temperate & Boreal Forest", "Peatland & Smoldering",
        "Wooster et al. (0.368 kg/MJ)", "Wooster–Freeborn midpoint (0.411 kg/MJ)",
        "Estimated CO₂", "Estimated PM2.5 smoke", "Dry biomass burned", "Passenger cars equivalent",
        "Download emissions CSV", "Method & uncertainty notes",
        "Situation report (Print / PDF)", "Export report",
        "Download printable report (HTML → PDF)",
        "Print / Save as PDF", "Situation Report", "Executive summary",
        "Annual Fire Stripes", "Carbon & Smoke Estimate",
        "Top Historical Anomaly Days", "Interpretation Notes", "Important Limitations",
        # Months
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
        "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    _translate_visible_parts(static_phrases, target_language)
    cache = _load_lang_cache(target_language)
    if sum(1 for p in static_phrases if p in cache) >= 15:
        st.session_state[warm_key] = True


_OPTION_WIDGETS = {"selectbox", "multiselect", "radio", "pills"}

_TRANSLATED_METHODS = (
    "markdown", "title", "header", "subheader", "caption", "write", "text",
    "info", "warning", "error", "success", "toast", "button", "form_submit_button",
    "metric", "text_input", "text_area", "number_input", "selectbox", "multiselect",
    "radio", "checkbox", "toggle", "slider", "select_slider", "pills", "date_input",
    "time_input", "file_uploader", "color_picker", "tabs", "expander", "download_button",
    "dataframe", "table", "plotly_chart", "link_button",
)


_NO_MATCH = object()


def _restore_option_value(value, options, fmt, default_index):
    """Map a value returned by an option widget back to one of the ORIGINAL options.

    Recent Streamlit versions match a choice by its displayed label. Because labels are
    translated (and can change between reruns while translations load), a stale label can
    come back as a raw string such as "Keine" instead of the original option "None".
    """
    def fix_one(val):
        try:
            if val in options:
                return val
        except Exception:
            return val
        if isinstance(val, str):
            for opt in options:
                try:
                    if str(opt) == val or (fmt is not None and fmt(opt) == val):
                        return opt
                except Exception:
                    continue
        return _NO_MATCH

    if value is None:
        return value
    if isinstance(value, (list, tuple)):
        fixed = [fix_one(v) for v in value]
        return [v for v in fixed if v is not _NO_MATCH]
    fixed = fix_one(value)
    if fixed is not _NO_MATCH:
        return fixed
    if isinstance(default_index, int) and 0 <= default_index < len(options):
        return options[default_index]
    return value


def _make_translated_wrapper(original, method_name, has_self=False):
    offset = 1 if has_self else 0

    def translated_method(*args, **kwargs):
        target_language = _current_language()
        if kwargs.get("key") == "_burn_record_language" or target_language == "en":
            return original(*args, **kwargs)

        args = list(args)
        if method_name == "write":
            for i in range(offset, len(args)):
                if isinstance(args[i], str):
                    args[i] = _translate_markup(args[i])
        else:
            if offset < len(args) and isinstance(args[offset], str):
                args[offset] = _translate_markup(args[offset])

        for key in ("label", "help", "placeholder", "delta_description"):
            if isinstance(kwargs.get(key), str):
                kwargs[key] = _translate_markup(kwargs[key])

        restore_opts = None
        restore_index = None
        if method_name in _OPTION_WIDGETS:
            # Pre-translate all string options in one single batched network call
            opts_idx = offset + 1
            raw_opts = kwargs.get("options") if "options" in kwargs else (args[opts_idx] if opts_idx < len(args) else None)
            orig_fmt = kwargs.get("format_func")
            if raw_opts is not None:
                try:
                    opt_list = list(raw_opts)
                    restore_opts = opt_list
                    if method_name in ("selectbox", "radio"):
                        restore_index = kwargs["index"] if "index" in kwargs else (
                            args[offset + 2] if len(args) > offset + 2 else 0
                        )
                    rendered = [
                        (orig_fmt(v) if orig_fmt is not None else v)
                        for v in opt_list
                    ]
                    str_opts = [s for s in rendered if isinstance(s, str)]
                    if str_opts:
                        _translate_visible_parts(str_opts, target_language)
                except Exception:
                    pass

            if orig_fmt is None:
                kwargs["format_func"] = (
                    lambda v: _translate_text(v) if isinstance(v, str) else str(v)
                )
            else:
                kwargs["format_func"] = lambda v, _fn=orig_fmt: (
                    _translate_text(res) if isinstance((res := _fn(v)), str) else str(res)
                )

        if method_name == "tabs":
            if offset < len(args) and isinstance(args[offset], (list, tuple)):
                args[offset] = [_translate_markup(item) for item in args[offset]]

        if method_name in ("dataframe", "table"):
            if offset < len(args) and isinstance(args[offset], pd.DataFrame):
                frame = args[offset].copy()
                col_strs = [str(col) for col in frame.columns]
                _translate_visible_parts(col_strs, target_language)
                frame.columns = [_translate_markup(col) for col in col_strs]
                args[offset] = frame

        if method_name == "plotly_chart":
            if offset < len(args):
                args[offset] = _translate_plotly_figure(args[offset])

        result = original(*args, **kwargs)
        if restore_opts is not None:
            try:
                result = _restore_option_value(result, restore_opts, kwargs.get("format_func"), restore_index)
            except Exception:
                pass
        return result

    translated_method._burn_translation_wrapped = True
    try:
        translated_method.__wrapped__ = original
        translated_method.__signature__ = inspect.signature(original)
    except Exception:
        pass
    return translated_method


try:
    from streamlit.delta_generator import DeltaGenerator
    for _method in _TRANSLATED_METHODS:
        _original = getattr(DeltaGenerator, _method, None)
        if _original is not None and not getattr(_original, "_burn_translation_wrapped", False):
            setattr(DeltaGenerator, _method, _make_translated_wrapper(_original, _method, has_self=True))
except Exception:
    pass

for _target in (st, getattr(st, "sidebar", None)):
    if _target is None:
        continue
    for _method in _TRANSLATED_METHODS:
        _original = getattr(_target, _method, None)
        if _original is not None and not getattr(_original, "_burn_translation_wrapped", False):
            setattr(_target, _method, _make_translated_wrapper(_original, _method, has_self=False))


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / ".cache"
NE_PATH = BASE_DIR / "ne_countries.geojson"
if not NE_PATH.exists():
    NE_PATH = Path("ne_countries.geojson")

MODIS_COLOR = "#22D3EE"
VIIRS_COLOR = "#A78BFA"
OTHER_COLOR = "#8f8f8f"
AOI_COLOR = "#FACC15"
SAGE_COLOR = "#8fb369"
DAY_COLOR = "#f2b138"
NIGHT_COLOR = "#5b8fd9"

FONT_UI = '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
FONT_DISPLAY = '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'
FONT_PLOT = "Arial, sans-serif"

SENSOR_COLORS = {"MODIS": MODIS_COLOR, "VIIRS": VIIRS_COLOR, "UNKNOWN": OTHER_COLOR}
LEVEL_COLORS = {
    "much_more": "#FF5A1F",
    "more": "#FFA94D",
    "typical": "#5B6B7D",
    "less": "#5E8FD6",
    "much_less": "#3E64B0",
    "partial": "#3A424C",
}
LEVEL_LABELS = {
    "low": "Below normal",
    "normal": "Normal range",
    "elevated": "Above normal",
    "high": "Unusually high",
    "much_more": "Much heavier",
    "more": "Heavier than usual",
    "typical": "Typical year",
    "less": "Quieter than usual",
    "much_less": "Much quieter",
    "partial": "Partial record",
}

ALIASES = {
    "ivory coast": "côte d'ivoire",
    "east timor": "timor-leste",
    "türkiye": "turkey",
    "turkiye": "turkey",
    "vatican city": "vatican",
    "united states": "united states of america",
    "sao tome": "são tomé and principe",
    "bosnia and herzegovina": "bosnia and herz.",
    "central african republic": "central african rep.",
    "democratic republic of the congo": "dem. rep. congo",
    "republic of the congo": "congo",
    "dominican republic": "dominican rep.",
    "solomon islands": "solomon is.",
    "south sudan": "s. sudan",
    "equatorial guinea": "eq. guinea",
    "dr congo": "dem. rep. congo",
    "drc": "dem. rep. congo",
    "congo republic": "congo",
    "czech republic": "czechia",
    "russian federation": "russia",
    "falkland islands": "falkland is.",
}

# Microstates left out of 110m Natural Earth polygons must be done
MANUAL_REGIONS = {
    "andorra": (42.4, 42.75, 1.4, 1.8),
    "liechtenstein": (47.0, 47.3, 9.5, 9.65),
    "monaco": (43.72, 43.78, 7.4, 7.5),
    "san marino": (43.88, 43.99, 12.4, 12.5),
    "vatican": (41.89, 41.93, 12.44, 12.47),
    "malta": (35.8, 36.1, 14.2, 14.65),
    "singapore": (1.2, 1.5, 103.6, 104.1),
    "bahrain": (25.7, 26.4, 50.3, 50.95),
    "maldives": (-0.7, 7.4, 72.6, 73.9),
    "mauritius": (-20.6, -19.9, 57.3, 57.95),
    "seychelles": (-4.8, -4.5, 55.2, 55.7),
    "comoros": (-13.0, -11.3, 43.1, 45.3),
    "sao tome and principe": (0.0, 2.3, 6.2, 7.6),
    "dominica": (15.15, 15.7, -61.55, -61.15),
    "grenada": (11.9, 12.3, -61.85, -61.55),
    "saint lucia": (13.7, 14.1, -61.1, -60.85),
    "saint vincent and the grenadines": (12.5, 13.45, -61.55, -61.05),
    "antigua and barbuda": (16.95, 17.75, -61.95, -61.6),
    "saint kitts and nevis": (17.2, 17.45, -62.9, -62.55),
    "barbados": (13.0, 13.45, -59.75, -59.35),
    "trinidad and tobago": (10.0, 11.35, -61.95, -60.5),
    "tonga": (-23.0, -15.4, -176.0, -173.0),
    "samoa": (-14.05, -13.4, -172.85, -171.3),
    "vanuatu": (-20.3, -13.0, 166.4, 170.2),
    "kiribati": (-11.5, 5.0, 168.0, 180.0),
    "tuvalu": (-11.2, -5.6, 175.0, 180.0),
    "palau": (2.7, 8.2, 134.0, 134.8),
    "marshall islands": (4.5, 15.0, 160.7, 172.2),
    "nauru": (-0.55, -0.45, 166.85, 166.95),
    "cape verde": (14.8, 17.2, -25.4, -22.6),
}

# Keeping overseas territories from blowing up country zoom boxes, will mess up cords
OVERRIDES = {
    "france": (41.0, 51.5, -5.5, 9.8),
    "united states of america": (24.0, 50.0, -125.0, -66.5),
    "russia": (41.0, 70.0, 27.0, 180.0),
    "fiji": (-20.3, -15.5, 176.5, 180.0),
    "new zealand": (-47.5, -34.0, 166.0, 179.0),
}

WANTED = {
    "latitude", "longitude", "acq_date", "acq_time", "satellite", "instrument",
    "confidence", "brightness", "bright_ti4", "type", "frp",
}

PLATFORM_MAP = {
    "N": "SNPP", "NPP": "SNPP", "SNPP": "SNPP", "S-NPP": "SNPP", "SUOMI-NPP": "SNPP",
    "1": "NOAA-20", "1.0": "NOAA-20", "N20": "NOAA-20", "NOAA-20": "NOAA-20", "NOAA20": "NOAA-20",
    "2": "NOAA-21", "2.0": "NOAA-21", "N21": "NOAA-21", "NOAA-21": "NOAA-21", "NOAA21": "NOAA-21",
    "T": "Terra", "TERRA": "Terra",
    "A": "Aqua", "AQUA": "Aqua",
}
MODIS_PLATFORMS = {"Terra", "Aqua"}
VIIRS_PLATFORMS = {"SNPP", "NOAA-20", "NOAA-21"}


def normalize_platform(sat: pd.Series) -> pd.Series:
    # Category-level mapping: avoids materializing millions of Python strings on huge countries like russia
    if isinstance(sat.dtype, pd.CategoricalDtype):
        sat_cats = list(sat.cat.categories)
        plat_per_cat = [
            PLATFORM_MAP.get(str(c).strip().upper(), "UNKNOWN") for c in sat_cats
        ]
        plat_cats = sorted(set(plat_per_cat) | {"UNKNOWN"})
        unknown = plat_cats.index("UNKNOWN")
        lookup = np.array([plat_cats.index(p) for p in plat_per_cat] or [unknown], dtype=np.int16)
        codes = sat.cat.codes.to_numpy()
        # Missing satellite values (code -1) are labelled UNKNOWN, not dropped
        new_codes = np.where(codes >= 0, lookup[np.clip(codes, 0, None)], unknown).astype(np.int16)
        return pd.Series(
            pd.Categorical.from_codes(new_codes, categories=plat_cats),
            index=sat.index,
        )
    s = sat.astype(str).str.strip().str.upper()
    return s.map(PLATFORM_MAP).fillna("UNKNOWN")


def infer_sensor(df: pd.DataFrame, platform: pd.Series) -> pd.Series:
    # avoiding a 25M-row object-dtype string column. (integer codes)
    codes = np.full(len(df), 2, dtype=np.int8)  # 0=MODIS 1=VIIRS 2=UNKNOWN
    if "brightness" in df:
        codes[df["brightness"].notna().to_numpy()] = 0
    if "bright_ti4" in df:
        codes[df["bright_ti4"].notna().to_numpy()] = 1
    codes[platform.isin(MODIS_PLATFORMS).to_numpy()] = 0
    codes[platform.isin(VIIRS_PLATFORMS).to_numpy()] = 1
    if "instrument" in df:
        ins = df["instrument"]
        if isinstance(ins.dtype, pd.CategoricalDtype):
            cats = ins.cat.categories.astype(str).str.upper()
            modis_cats = set(ins.cat.categories[np.asarray(cats.str.contains("MODIS", na=False))])
            viirs_cats = set(ins.cat.categories[np.asarray(cats.str.contains("VIIRS", na=False))])
            codes[ins.isin(modis_cats).to_numpy()] = 0
            codes[ins.isin(viirs_cats).to_numpy()] = 1
        else:
            ins_up = ins.astype(str).str.upper()
            codes[ins_up.str.contains("MODIS", na=False).to_numpy()] = 0
            codes[ins_up.str.contains("VIIRS", na=False).to_numpy()] = 1
    return pd.Categorical.from_codes(codes, categories=["MODIS", "VIIRS", "UNKNOWN"])


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        df.columns = [c.strip().lower() for c in df.columns]
        return df[[c for c in df.columns if c in WANTED]].copy()
    header = pd.read_csv(path, nrows=0).columns
    keep = [c for c in header if c.strip().lower() in WANTED]
    try:
        # The pyarrow reader parses multi-million-row CSVs several times faster
        df = pd.read_csv(path, usecols=keep, engine="pyarrow")
    except Exception:
        text_cols = {c: str for c in keep if c.strip().lower() in ("satellite", "instrument", "confidence")}
        df = pd.read_csv(path, usecols=keep, dtype=text_cols, low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def _to_date(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.normalize()
    d = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    if d.isna().mean() > 0.01:
        d = pd.to_datetime(s, errors="coerce")
    return d.dt.normalize()


def _parse_file(path: Path):
    df = _read_table(path)
    df["acq_date"] = _to_date(df["acq_date"])
    df = df.dropna(subset=["latitude", "longitude", "acq_date"])
    for c in ("satellite", "instrument", "confidence"):
        if c in df:
            # category keeps multi-million-row files (Russia, Angola) in RAM
            df[c] = df[c].astype("category")

    subset = [c for c in ("latitude", "longitude", "acq_date", "acq_time", "satellite") if c in df]
    df = df.drop_duplicates(subset=subset)

    platform = normalize_platform(df["satellite"]) if "satellite" in df else pd.Series("UNKNOWN", index=df.index)
    sensor = infer_sensor(df, platform)

    # MODIS confidence is 0-100, VIIRS uses l/n/h
    lowconf = pd.Series(False, index=df.index)
    if "confidence" in df:
        c = df["confidence"]
        if isinstance(c.dtype, pd.CategoricalDtype):
            cats = c.cat.categories.astype(str).str.strip().str.lower()
            flags = np.asarray(
                (pd.to_numeric(cats, errors="coerce") < 30) | cats.isin(["l", "low"])
            ).astype(bool)
            codes = c.cat.codes.to_numpy()
            if len(flags):
                low = flags[np.clip(codes, 0, None)] & (codes >= 0)
            else:
                low = np.zeros(len(df), dtype=bool)
            lowconf = pd.Series(low, index=df.index)
        else:
            c = c.astype(str).str.strip().str.lower()
            lowconf = (pd.to_numeric(c, errors="coerce") < 30) | c.isin(["l", "low"])

    # FIRMS type: 0 = vegetation fire, 1-3 = volcano / industrial / offshore | dectating the type
    firms_type = pd.Series(np.nan, index=df.index, dtype="float32")
    nonveg = pd.Series(False, index=df.index)
    if "type" in df:
        t = pd.to_numeric(df["type"], errors="coerce")
        nonveg = t.notna() & (t != 0)
        firms_type = t.astype("float32")

    # Convert UTC acq_time + longitude into approximate local solar hour (0..23, -1 if missing##)
    local_hour = np.full(len(df), -1, dtype=np.int8)
    if "acq_time" in df:
        t_num = pd.to_numeric(df["acq_time"], errors="coerce")
        valid_t = t_num.notna() & df["longitude"].notna()
        if valid_t.any():
            hh = np.floor(t_num[valid_t].to_numpy(float) / 100.0).clip(0, 23)
            mm = (t_num[valid_t].to_numpy(float) % 100.0).clip(0, 59)
            lon = df.loc[valid_t, "longitude"].to_numpy(float)
            solar = np.floor((hh + mm / 60.0 + lon / 15.0) % 24.0).astype(np.int8)
            local_hour[valid_t.to_numpy()] = solar

    frp = (
        pd.to_numeric(df["frp"], errors="coerce")
        if "frp" in df
        else pd.Series(0.0, index=df.index)
    )
    frp = frp.clip(lower=0).fillna(0).astype("float32")

    out = pd.DataFrame({
        "latitude": df["latitude"].astype("float32"),
        "longitude": df["longitude"].astype("float32"),
        "acq_date": df["acq_date"],
        "sensor": sensor.astype("category"),
        "platform": platform.astype("category"),
        "local_hour": local_hour,
        "lowconf": lowconf.to_numpy(),
        "nonveg": nonveg.to_numpy(),
        "firms_type": firms_type.to_numpy(),
        "frp": frp.to_numpy(),
    }).reset_index(drop=True)
    flags = {
        "has_conf": "confidence" in df,
        "has_type": "type" in df,
        "has_platform": "satellite" in df,
        "has_time": bool((local_hour >= 0).any()),
        "n_raw": int(len(out)),
        "n_nonveg_total": int(nonveg.sum()),
        "n_lowconf_total": int(lowconf.sum()),
        "has_frp": bool((frp > 0).any()),
    }
    return out, flags


def _cache_paths(path: Path):
    stat = path.stat()
    tag = f"{path.stem}.{stat.st_size}.{int(stat.st_mtime)}"
    return CACHE_DIR / f"{tag}.parquet", CACHE_DIR / f"{tag}.json"


@st.cache_resource(show_spinner="Reading the hotspot file (first time only)…", max_entries=2)
def read_file(path_str: str, mtime: float):
    """Parse a FIRMS file once. A cleaned copy is kept in data/.cache so later
    launches of the app load in seconds instead of re-parsing the CSV."""
    path = Path(path_str)
    pq_path, js_path = _cache_paths(path)
    if pq_path.exists() and js_path.exists():
        try:
            return pd.read_parquet(pq_path), json.loads(js_path.read_text())
        except Exception:
            pass  # a damaged cache just means we parse again
    out, flags = _parse_file(path)
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for old in CACHE_DIR.glob(f"{path.stem}.*"):
            old.unlink(missing_ok=True)
        out.to_parquet(pq_path, index=False)
        js_path.write_text(json.dumps(flags))
    except Exception:
        pass  # read-only folder: the in-memory cache still works
    return out, flags


# Approximate FIRMS data start per platform (launch + commissioning). A quiet
# region's first detection can lag the real start by years, which would
# under-count the active constellation — weights use these, not first_seen.
PLATFORM_START = {
    "Terra": pd.Timestamp("2000-11-01"),
    "Aqua": pd.Timestamp("2002-07-01"),
    "SNPP": pd.Timestamp("2012-01-01"),
    "NOAA-20": pd.Timestamp("2018-01-01"),
    "NOAA-21": pd.Timestamp("2023-01-01"),
}


@st.cache_resource(show_spinner="Calibrating MODIS and VIIRS records…", max_entries=3)
def build_dataset(path_str, mtime, drop_low, veg_only, viirs_mode, seasonal, min_monthly, calib_end_year=None):
    raw, flags = read_file(path_str, mtime)
    first_seen = raw.groupby("platform", observed=True)["acq_date"].min()
    active_since = first_seen.copy()
    for plat, start in PLATFORM_START.items():
        if plat in active_since.index:
            active_since.loc[plat] = min(active_since.loc[plat], start)

    df = raw
    if drop_low:
        df = df[~df["lowconf"]]
    if veg_only:
        df = df[~df["nonveg"]]
    df = df.drop(columns=["lowconf", "nonveg"]).copy()
    n_after_qc = len(df)

    df["ym"] = df["acq_date"].values.astype("datetime64[M]").astype("datetime64[ns]")
    raw_monthly = df.groupby(["ym", "sensor", "platform"], observed=True).size().reset_index(name="n")

    if viirs_mode == "snpp" and ((df["sensor"] == "VIIRS") & (df["platform"] == "SNPP")).any():
        df = df[(df["sensor"] != "VIIRS") | (df["platform"] == "SNPP")]

    # Normalize each detection by active constellation size on that date
    w0 = np.ones(len(df))
    for sensor in ("MODIS", "VIIRS"):
        mask = (df["sensor"] == sensor).to_numpy()
        if not mask.any():
            continue
        plats = [str(p) for p in df.loc[mask, "platform"].unique()]
        firsts = np.sort(active_since.reindex(plats).to_numpy(dtype="datetime64[ns]"))
        dates = df.loc[mask, "acq_date"].to_numpy(dtype="datetime64[ns]")
        n_active = np.searchsorted(firsts, dates, side="right")
        w0[mask] = 1.0 / np.maximum(n_active, 1)
    df["w0"] = w0

    modis = (df["sensor"] == "MODIS").to_numpy()
    viirs = (df["sensor"] == "VIIRS").to_numpy()
    has_both = modis.any() and viirs.any()

    info = {
        "has_both": has_both,
        "factor": 1.0,
        "factor_ci": None,
        "seasonal_map": {m: 1.0 for m in range(1, 13)},
        "split": None,
        "overlap": pd.DataFrame(),
        "corr": np.nan,
        "err_single": np.nan,
        "err_seasonal": np.nan,
        "err_loyo": np.nan,
        "n_valid": 0,
        "raw_monthly": raw_monthly,
        "flags": flags,
        "n_raw": flags["n_raw"],
        "n_after_qc": n_after_qc,
        "first_seen": {str(k): v for k, v in first_seen.items() if str(k) != "UNKNOWN"},
        "platforms": {
            s: sorted(map(str, df.loc[df["sensor"] == s, "platform"].unique()))
            for s in ("MODIS", "VIIRS")
        },
    }

    f = np.ones(len(df))
    keep = np.ones(len(df), dtype=bool)

    if has_both:
        viirs_first = df.loc[viirs, "acq_date"].min()
        split = viirs_first + pd.offsets.MonthBegin(0)
        info["split"] = split

        monthly = df.groupby(["ym", "sensor"], observed=True)["w0"].sum().unstack(fill_value=0)
        for s in ("MODIS", "VIIRS"):
            if s not in monthly:
                monthly[s] = 0.0
        ov = monthly.loc[monthly.index >= split, ["MODIS", "VIIRS"]].copy()

        # Recent overlap months are excluded from the fit: Terra/Aqua orbit
        # drift since ~2020 shifts overpass times and biases the ratio.
        year_ok = ov.index.year <= calib_end_year if calib_end_year else True
        valid = (ov["MODIS"] >= min_monthly) & (ov["VIIRS"] >= min_monthly) & year_ok
        if valid.sum() < 6:
            valid = (ov["MODIS"] > 0) & (ov["VIIRS"] > 0) & year_ok
        ov["ratio"] = ov["VIIRS"] / ov["MODIS"].replace(0, np.nan)
        ov["valid"] = valid

        factor, seasonal_map = 1.0, {m: 1.0 for m in range(1, 13)}
        if valid.sum() >= 1:
            ratios = ov.loc[valid, "ratio"]
            factor = float(ratios.median())
            by_m = ratios.groupby(ratios.index.month).median()
            cnt = ratios.groupby(ratios.index.month).size()
            seasonal_map = {m: float(by_m[m]) if cnt.get(m, 0) >= 2 else factor for m in range(1, 13)}

            m_arr = ov.loc[valid, "MODIS"].to_numpy(float)
            v_arr = ov.loc[valid, "VIIRS"].to_numpy(float)
            yrs = ov.index[valid].year.to_numpy()
            mons = ov.index[valid].month.to_numpy()
            info["err_single"] = float(np.median(np.abs(m_arr * factor - v_arr) / v_arr))
            fm = np.array([seasonal_map[k] for k in mons])
            info["err_seasonal"] = float(np.median(np.abs(m_arr * fm - v_arr) / v_arr))
            if len(m_arr) >= 3:
                info["corr"] = float(np.corrcoef(m_arr, v_arr)[0, 1])
                rng = np.random.default_rng(0)
                r_arr = v_arr / m_arr
                boots = [np.median(rng.choice(r_arr, len(r_arr))) for _ in range(500)]
                info["factor_ci"] = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))

            # Leave one year out sanity check so we don't overfit
            errs = []
            for y in np.unique(yrs):
                te = yrs == y
                tr = ~te
                if tr.sum() >= 3:
                    fy = float(np.median(v_arr[tr] / m_arr[tr]))
                    errs.append(float(np.median(np.abs(m_arr[te] * fy - v_arr[te]) / v_arr[te])))
            if errs:
                info["err_loyo"] = float(np.median(errs))

        info.update(
            factor=factor,
            seasonal_map=seasonal_map,
            overlap=ov.reset_index(),
            n_valid=int(valid.sum()),
        )

        if seasonal:
            lookup = np.array([seasonal_map[m] for m in range(1, 13)])
            months = df["acq_date"].dt.month.to_numpy()
            f[modis] = lookup[months[modis] - 1]
        else:
            f[modis] = factor

        ym = df["ym"]
        keep = (
            (modis & (ym < split).to_numpy())
            | (viirs & (ym >= split).to_numpy())
            | (~modis & ~viirs)
        )

    df["weight"] = df["w0"].to_numpy() * f
    # FRP is fire intensity (MW), not a detection count: average it across the active constellation via w0 but do not apply the MODIS to VIIRS rate factor.
    df["frp_w"] = df["frp"].to_numpy(float) * df["w0"].to_numpy(float)
    df = df[keep].drop(columns=["w0"])
    df["year"] = df["acq_date"].dt.year
    df["month"] = df["acq_date"].dt.month
    df = df.reset_index(drop=True)
    info["n_final"] = len(df)
    info["dmin"] = df["acq_date"].min().date() if len(df) else None
    info["dmax"] = df["acq_date"].max().date() if len(df) else None
    return df, info


@st.cache_resource(show_spinner=False, max_entries=4)
def archive_area(path_str, mtime, drop_low, veg_only, viirs_mode, seasonal, min_monthly, aoi_wkt, calib_end_year=None):
    """The whole cleaned archive restricted to an area (no copy when there is no area).
    Cached once per area so the point-in-polygon test is not repeated by get_sub,
    the year verdicts, the alert days or the previous-year comparison."""
    hot, _ = build_dataset(path_str, mtime, drop_low, veg_only, viirs_mode, seasonal, min_monthly, calib_end_year)
    return apply_aoi(hot, shapely_wkt.loads(aoi_wkt)) if aoi_wkt else hot


@st.cache_resource(show_spinner=False, max_entries=6)
def get_sub(path_str, mtime, drop_low, veg_only, viirs_mode, seasonal, min_monthly, d0, d1, aoi_wkt, calib_end_year=None):
    """The cleaned record restricted to a date range and (optionally) an area.
    The area is applied first, through the cached archive_area frame, so moving the
    date slider only slices rows instead of re-running the polygon test.
    Cached as a resource; treat the result as read-only."""
    _, info = build_dataset(path_str, mtime, drop_low, veg_only, viirs_mode, seasonal, min_monthly, calib_end_year)
    arch = archive_area(path_str, mtime, drop_low, veg_only, viirs_mode, seasonal, min_monthly, aoi_wkt, calib_end_year)
    lo, hi = pd.Timestamp(d0), pd.Timestamp(d1)
    if info["dmin"] is not None and lo.date() <= info["dmin"] and hi.date() >= info["dmax"]:
        return arch  # full range: no copy
    return arch[(arch["acq_date"] >= lo) & (arch["acq_date"] <= hi)]


def theil_sen(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    slopes = [(y[j] - y[i]) / (x[j] - x[i]) for i, j in combinations(range(len(x)), 2)]
    slope = float(np.median(slopes))
    return slope, float(np.median(y - slope * x))


def rel_trend(series: pd.Series, years_full):
    if len(years_full) < 5:
        return None
    y = series.reindex(years_full).fillna(0).to_numpy(float)
    med = float(np.median(y))
    if med <= 0:
        return None
    slope, icpt = theil_sen(years_full, y)
    return slope / med * 100, slope, icpt


def circle_polygon(lon, lat, radius_m, n=72):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    dlat = (radius_m / 111320.0) * np.sin(ang)
    dlon = (radius_m / (111320.0 * max(np.cos(np.radians(lat)), 0.05))) * np.cos(ang)
    return Polygon(list(zip(lon + dlon, lat + dlat)))


def drawing_to_polygon(feat):
    g = (feat or {}).get("geometry") or {}
    props = (feat or {}).get("properties") or {}
    if g.get("type") == "Polygon":
        poly = shape(g)
    elif g.get("type") == "Point" and props.get("radius"):
        lon, lat = g["coordinates"][:2]
        poly = circle_polygon(lon, lat, float(props["radius"]))
    else:
        return None
    if not poly.is_valid:
        poly = poly.buffer(0)
    return None if poly.is_empty else poly


def _contains_xy(poly, x, y):
    return shapely.contains_xy(poly, x, y)


def apply_aoi(df: pd.DataFrame, poly) -> pd.DataFrame:
    minx, miny, maxx, maxy = poly.bounds
    near = df[
        (df["longitude"] >= minx) & (df["longitude"] <= maxx)
        & (df["latitude"] >= miny) & (df["latitude"] <= maxy)
    ]
    if near.empty:
        return near
    inside = _contains_xy(poly, near["longitude"].to_numpy(float), near["latitude"].to_numpy(float))
    return near[inside]


# ---- Custom AOI file upload (GeoJSON, KML, GeoPackage, zipped Shapefile) ---
def _force_2d_valid(geom):
    if geom is None or geom.is_empty:
        return None
    try:
        geom = shapely.force_2d(geom)
    except Exception:
        try:
            geom = shapely_wkt.loads(shapely_wkt.dumps(geom, output_dimension=2))
        except Exception:
            pass
    try:
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
    except Exception:
        try:
            geom = geom.buffer(0)
        except Exception:
            pass
    if geom is None or geom.is_empty:
        return None
    return geom


def _extract_polygons(geom):
    """Keep only Polygon/MultiPolygon components from any geometry or GeometryCollection."""
    geom = _force_2d_valid(geom)
    if geom is None:
        return None
    gt = geom.geom_type
    if gt in ("Polygon", "MultiPolygon"):
        return geom
    if gt == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty]
        if not polys:
            return None
        return _force_2d_valid(unary_union(polys))
    return None


def _buffer_geom_km(geom, buffer_km: float):
    """Approximate metric buffer in km around WGS84 point/line geometries."""
    geom = _force_2d_valid(geom)
    if geom is None:
        return None
    radius_m = max(float(buffer_km), 0.1) * 1000.0
    if geom.geom_type == "Point":
        return circle_polygon(geom.x, geom.y, radius_m)
    try:
        gdf_tmp = gpd.GeoDataFrame(geometry=[geom], crs="EPSG:4326").to_crs("EPSG:6933")
        buf = gdf_tmp.geometry.buffer(radius_m).to_crs("EPSG:4326").iloc[0]
        return _extract_polygons(buf)
    except Exception:
        c = geom.centroid
        deg = radius_m / (111320.0 * max(np.cos(np.radians(c.y)), 0.15))
        return _extract_polygons(geom.buffer(deg))


def _parse_kml_xml_fallback(kml_path: Path):
    """Pure-Python KML fallback if GDAL/Fiona KML driver is unavailable."""
    import xml.etree.ElementTree as ET
    from shapely.geometry import LineString

    tree = ET.parse(kml_path)
    root = tree.getroot()
    rows = []
    for idx, pm in enumerate(root.iter()):
        if not pm.tag.lower().endswith("placemark"):
            continue
        name = None
        for child in pm:
            if child.tag.lower().endswith("name") and child.text and child.text.strip():
                name = child.text.strip()
                break
        label = name or f"Placemark {idx + 1}"
        geoms = []
        for elem in pm.iter():
            tag = elem.tag.lower()
            if tag.endswith("polygon"):
                coords_nodes = [c for c in elem.iter() if c.tag.lower().endswith("coordinates") and c.text]
                if not coords_nodes:
                    continue
                rings = []
                for cn in coords_nodes:
                    pts = []
                    for tok in cn.text.strip().split():
                        parts = tok.split(",")
                        if len(parts) >= 2:
                            try:
                                pts.append((float(parts[0]), float(parts[1])))
                            except ValueError:
                                continue
                    if len(pts) >= 3:
                        rings.append(pts)
                if rings:
                    geoms.append(Polygon(rings[0], rings[1:]))
            elif tag.endswith("linestring"):
                for cn in elem.iter():
                    if cn.tag.lower().endswith("coordinates") and cn.text:
                        pts = []
                        for tok in cn.text.strip().split():
                            parts = tok.split(",")
                            if len(parts) >= 2:
                                try:
                                    pts.append((float(parts[0]), float(parts[1])))
                                except ValueError:
                                    continue
                        if len(pts) >= 2:
                            geoms.append(LineString(pts))
            elif tag.endswith("point"):
                for cn in elem.iter():
                    if cn.tag.lower().endswith("coordinates") and cn.text:
                        for tok in cn.text.strip().split():
                            parts = tok.split(",")
                            if len(parts) >= 2:
                                try:
                                    geoms.append(Point(float(parts[0]), float(parts[1])))
                                except ValueError:
                                    continue
        if geoms:
            rows.append({"name": label, "geometry": unary_union(geoms) if len(geoms) > 1 else geoms[0]})
    if not rows:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def _read_vector_file(target: Path) -> gpd.GeoDataFrame:
    ext = target.suffix.lower()
    if ext == ".kml":
        try:
            return gpd.read_file(target)
        except Exception:
            try:
                import fiona
                fiona.drvsupport.supported_drivers["KML"] = "rw"
                fiona.drvsupport.supported_drivers["LIBKML"] = "rw"
                return gpd.read_file(target, driver="KML", engine="fiona")
            except Exception:
                return _parse_kml_xml_fallback(target)
    return gpd.read_file(target)


@st.cache_data(show_spinner=False, max_entries=8)
def parse_uploaded_aoi(file_bytes: bytes, file_name: str, buffer_km: float = 5.0) -> dict:
    """Parse GeoJSON, KML, GeoPackage, or zipped Shapefile into sanitized WGS84 polygons."""
    res = {
        "geoms": [],
        "union_wkt": None,
        "assumed_crs": False,
        "buffered": False,
        "n_features": 0,
        "error": None,
    }
    if not file_bytes:
        res["error"] = "The uploaded file is empty."
        return res

    ext = Path(file_name).suffix.lower()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_path = tmp / Path(file_name).name
            raw_path.write_bytes(file_bytes)

            target = raw_path
            if ext == ".zip":
                with zipfile.ZipFile(raw_path, "r") as zf:
                    for member in zf.infolist():
                        if member.is_dir():
                            continue
                        member_path = (tmp / member.filename).resolve()
                        if not str(member_path).startswith(str(tmp.resolve())):
                            continue
                        member_path.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(member) as src, open(member_path, "wb") as dst:
                            dst.write(src.read())
                candidates = []
                for pat in ("*.shp", "*.geojson", "*.json", "*.gpkg", "*.kml"):
                    candidates.extend(
                        p for p in tmp.rglob(pat)
                        if "__MACOSX" not in p.parts and not p.name.startswith("._")
                    )
                if not candidates:
                    res["error"] = "No .shp, .geojson, .gpkg, or .kml file found inside the ZIP archive."
                    return res
                target = candidates[0]

            gdf = _read_vector_file(target)
    except Exception as exc:
        res["error"] = f"Could not read {file_name}: {exc}"
        return res

    if gdf is None or gdf.empty or "geometry" not in gdf:
        res["error"] = "No geographic features were found in this file."
        return res

    gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)].copy()
    if gdf.empty:
        res["error"] = "All geometries in this file are empty."
        return res

    if gdf.crs is None:
        res["assumed_crs"] = True
        gdf = gdf.set_crs("EPSG:4326")
    else:
        try:
            gdf = gdf.to_crs("EPSG:4326")
        except Exception as exc:
            res["error"] = f"Could not reproject file to WGS84 (EPSG:4326): {exc}"
            return res

    name_col = None
    preferred = ("name", "title", "admin", "park", "region", "area", "label", "district", "province", "state", "id")
    lower_cols = {str(c).lower(): c for c in gdf.columns if c != "geometry"}
    for pref in preferred:
        if pref in lower_cols:
            name_col = lower_cols[pref]
            break
    if name_col is None:
        for c in gdf.columns:
            if c != "geometry" and gdf[c].dtype == object:
                name_col = c
                break

    poly_items = []
    seen_labels: dict[str, int] = {}

    def _unique_label(raw_val, idx: int) -> str:
        base = str(raw_val).strip() if raw_val is not None and pd.notna(raw_val) and str(raw_val).strip() else f"Feature {idx + 1}"
        base = base[:60]
        if base not in seen_labels:
            seen_labels[base] = 1
            return base
        seen_labels[base] += 1
        return f"{base} ({seen_labels[base]})"

    for idx in range(len(gdf)):
        raw_geom = gdf.geometry.iloc[idx]
        poly = _extract_polygons(raw_geom)
        if poly is not None:
            raw_lbl = gdf.iloc[idx][name_col] if name_col is not None else None
            poly_items.append((_unique_label(raw_lbl, idx), poly))

    if not poly_items:
        res["buffered"] = True
        for idx in range(len(gdf)):
            raw_geom = gdf.geometry.iloc[idx]
            poly = _buffer_geom_km(raw_geom, buffer_km)
            if poly is not None:
                raw_lbl = gdf.iloc[idx][name_col] if name_col is not None else None
                poly_items.append((_unique_label(raw_lbl, idx), poly))

    if not poly_items:
        res["error"] = "No usable polygon, line, or point geometry could be extracted from this file."
        return res

    all_polys = [p for _, p in poly_items]
    merged = _extract_polygons(unary_union(all_polys))
    if merged is None:
        res["error"] = "The extracted geometry was empty after validation."
        return res

    def _maybe_simplify(g):
        try:
            n_coords = shapely.get_num_coordinates(g)
            if n_coords > 8000:
                g2 = _extract_polygons(g.simplify(0.0005, preserve_topology=True))
                return g2 if g2 is not None else g
        except Exception:
            pass
        return g

    merged = _maybe_simplify(merged)
    res["union_wkt"] = merged.wkt
    res["n_features"] = len(poly_items)
    res["geoms"] = [(lbl, _maybe_simplify(p).wkt) for lbl, p in poly_items[:150]]
    return res


# ---- Carbon & Smoke Estimator constants (Wooster 2005; Freeborn 2008; Andreae 2019) ---
WOOSTER_CR = 0.368
FREEBORN_MIDPOINT_CR = 0.411
CARBON_UNCERTAINTY = 0.35
CO2_PER_CAR_YEAR_T = 4.6
CO2_PER_FLIGHT_T = 0.5

BIOME_EMISSION_FACTORS = {
    "Savanna & Grassland": {
        "co2": 1660.0, "pm25": 6.7, "co": 69.0, "ch4": 2.7,
        "desc": "Drylands, open rangeland, and mixed scrub",
    },
    "Agricultural Residue": {
        "co2": 1430.0, "pm25": 8.2, "co": 76.0, "ch4": 5.7,
        "desc": "Crop stubble and post-harvest field burning",
    },
    "Tropical & Subtropical Forest": {
        "co2": 1620.0, "pm25": 8.3, "co": 104.0, "ch4": 6.5,
        "desc": "Dense canopy and woodland fires",
    },
    "Temperate & Boreal Forest": {
        "co2": 1540.0, "pm25": 15.0, "co": 113.0, "ch4": 5.5,
        "desc": "Conifer, pine, and boreal wildfires",
    },
    "Peatland & Smoldering": {
        "co2": 1590.0, "pm25": 18.9, "co": 260.0, "ch4": 11.8,
        "desc": "Deep organic soils with heavy smoldering smoke",
    },
}

CARBON_CR_OPTIONS = {
    "Wooster et al. (0.368 kg/MJ)": WOOSTER_CR,
    "Wooster–Freeborn midpoint (0.411 kg/MJ)": FREEBORN_MIDPOINT_CR,
}


@st.cache_resource(show_spinner=False, max_entries=6)
def compute_carbon_smoke(skey, fuel_preset: str, duration_h: float, cr_kg_mj: float):
    """Estimate FRE, dry matter burned, CO2, PM2.5, CO, and CH4 from constellation-normalized FRP."""
    df = get_sub(*skey)
    if df is None or df.empty:
        return None
    col = "frp_w" if "frp_w" in df.columns else ("frp" if "frp" in df.columns else None)
    if col is None:
        return None
    frp_vals = pd.to_numeric(df[col], errors="coerce")
    mask = frp_vals.notna() & (frp_vals > 0)
    if not mask.any():
        return None

    work = df.loc[mask, ["acq_date", "year", "month", "sensor"]].copy()
    ef = BIOME_EMISSION_FACTORS.get(fuel_preset, BIOME_EMISSION_FACTORS["Savanna & Grassland"])
    dt_sec = float(duration_h) * 3600.0
    fre_mj = frp_vals.loc[mask].to_numpy(float) * dt_sec
    dm_kg = fre_mj * float(cr_kg_mj)

    work["fre_tj"] = fre_mj / 1e6
    work["dm_kt"] = dm_kg / 1e6
    work["co2_t"] = dm_kg * ef["co2"] / 1e6
    work["pm25_t"] = dm_kg * ef["pm25"] / 1e6
    work["co_t"] = dm_kg * ef["co"] / 1e6
    work["ch4_t"] = dm_kg * ef["ch4"] / 1e6

    ann = work.groupby("year", as_index=False).agg(
        n=("fre_tj", "size"),
        fre_tj=("fre_tj", "sum"),
        dm_kt=("dm_kt", "sum"),
        co2_t=("co2_t", "sum"),
        pm25_t=("pm25_t", "sum"),
        co_t=("co_t", "sum"),
        ch4_t=("ch4_t", "sum"),
    ).sort_values("year")
    ann["co2_kt"] = ann["co2_t"] / 1e3
    ann["co2_lo_kt"] = ann["co2_kt"] * (1.0 - CARBON_UNCERTAINTY)
    ann["co2_hi_kt"] = ann["co2_kt"] * (1.0 + CARBON_UNCERTAINTY)

    mon = work.groupby("month", as_index=False).agg(
        co2_t=("co2_t", "sum"),
        pm25_t=("pm25_t", "sum"),
        n=("fre_tj", "size"),
    )
    mon = pd.DataFrame({"month": list(range(1, 13))}).merge(mon, on="month", how="left").fillna(0.0)
    mon["month_name"] = [calendar.month_abbr[m] for m in mon["month"]]
    mon["co2_kt"] = mon["co2_t"] / 1e3
    tot_pm25 = float(work["pm25_t"].sum())
    mon["pm25_share_pct"] = (mon["pm25_t"] / tot_pm25 * 100.0) if tot_pm25 > 0 else 0.0

    daily = work.groupby("acq_date", as_index=False).agg(
        n=("fre_tj", "size"),
        fre_tj=("fre_tj", "sum"),
        co2_t=("co2_t", "sum"),
        pm25_t=("pm25_t", "sum"),
    ).sort_values("pm25_t", ascending=False)
    top_days = daily.head(10).copy()

    n_top5 = max(1, int(np.ceil(len(daily) * 0.05)))
    top5_smoke_share = float(daily.head(n_top5)["pm25_t"].sum() / tot_pm25 * 100.0) if tot_pm25 > 0 else 0.0
    peak_day_row = daily.iloc[0] if len(daily) else None

    tot_co2_t = float(work["co2_t"].sum())
    tot_dm_kt = float(work["dm_kt"].sum())
    tot_fre_tj = float(work["fre_tj"].sum())
    tot_co_t = float(work["co_t"].sum())
    tot_ch4_t = float(work["ch4_t"].sum())

    return {
        "n_valid": int(len(work)),
        "fuel_preset": fuel_preset,
        "fuel_desc": ef["desc"],
        "ef": ef,
        "duration_h": float(duration_h),
        "cr_kg_mj": float(cr_kg_mj),
        "fre_tj": tot_fre_tj,
        "dm_kt": tot_dm_kt,
        "co2_t": tot_co2_t,
        "co2_lo_t": tot_co2_t * (1.0 - CARBON_UNCERTAINTY),
        "co2_hi_t": tot_co2_t * (1.0 + CARBON_UNCERTAINTY),
        "pm25_t": tot_pm25,
        "pm25_lo_t": tot_pm25 * (1.0 - CARBON_UNCERTAINTY),
        "pm25_hi_t": tot_pm25 * (1.0 + CARBON_UNCERTAINTY),
        "co_t": tot_co_t,
        "ch4_t": tot_ch4_t,
        "cars_eq": tot_co2_t / CO2_PER_CAR_YEAR_T,
        "flights_eq": tot_co2_t / CO2_PER_FLIGHT_T,
        "top5_smoke_share": top5_smoke_share,
        "peak_day": peak_day_row["acq_date"] if peak_day_row is not None else None,
        "peak_day_pm25_t": float(peak_day_row["pm25_t"]) if peak_day_row is not None else 0.0,
        "peak_day_co2_t": float(peak_day_row["co2_t"]) if peak_day_row is not None else 0.0,
        "annual": ann,
        "monthly": mon,
        "top_days": top_days,
    }


def _fmt_mass_t(tons: float) -> str:
    if tons >= 1e6:
        return f"{tons / 1e6:,.2f} Mt"
    if tons >= 1e3:
        return f"{tons / 1e3:,.1f} kt"
    return f"{tons:,.0f} t"



def status_for(current: float, hist: pd.Series):
    n = len(hist)
    med = float(hist.median())
    pct = ((hist < current).sum() + 0.5 * (hist == current).sum()) / n * 100
    rank = int((hist > current).sum()) + 1
    if current == 0 and med == 0:
        label, level = "typical (no detections in most years)", "normal"
    elif pct < 25:
        label, level = "below the normal range", "low"
    elif pct <= 75:
        label, level = "within the normal range", "normal"
    elif pct <= 90:
        label, level = "above normal", "elevated"
    else:
        label, level = "unusually high", "high"
    return dict(label=label, level=level, pct=pct, rank=rank, n=n + 1, median=med)


def ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def fmt(n) -> str:
    return f"{n:,.0f}"


YEAR_LEVELS = [
    (1.5, "much_more", "A much heavier fire year than usual", "Running far above usual so far"),
    (1.2, "more", "More fire than usual", "Running above usual so far"),
    (0.8, "typical", "A typical fire year", "Tracking a typical year so far"),
    (0.6, "less", "Quieter than usual", "Running below usual so far"),
    (0.0, "much_less", "Much quieter than usual", "Running far below usual so far"),
]
MIN_RATED_YEARS = 4  #complete years needed before a year for it to be rated usual


def level_for(ratio):
    for lo, key, head, ytd_head in YEAR_LEVELS:
        if ratio >= lo:
            return key, head, ytd_head
    return YEAR_LEVELS[-1][1:]


def size_text(ratio, unit="the usual year"):
    if ratio is None:
        return "with no baseline year to compare"
    if ratio >= 2:
        return f"{ratio:.1f}× {unit}"
    if ratio >= 1.05:
        return f"{(ratio - 1) * 100:.0f}% above {unit}"
    if ratio <= 0.95:
        return f"{(1 - ratio) * 100:.0f}% below {unit}"
    return f"right at {unit}"


def rank_text(rank, n, noun):
    if n >= 3 and rank == 1:
        return f"It is the highest of {n} {noun}."
    if n >= 3 and rank == n:
        return f"It is the lowest of {n} {noun}."
    return f"It ranks {ordinal(rank)} highest of {n} {noun}."


def short_text(ratio):
    if ratio is None:
        return ""
    if abs(ratio - 1) < 0.005:
        return "at the usual level"
    return f"{ratio:.1f}× usual" if ratio >= 2 else f"{(ratio - 1) * 100:+.0f}% vs usual"


def _month_masks(pivot, lo, hi, tol=pd.Timedelta(3, unit="D")):
    """Which year/month cells are touched by, and fully inside, a date range."""
    covered = pd.DataFrame(False, index=pivot.index, columns=pivot.columns)
    full = covered.copy()
    for y in pivot.index:
        for mo in pivot.columns:
            s = pd.Timestamp(y, mo, 1)
            e = s + pd.offsets.MonthEnd(0)
            covered.loc[y, mo] = (e >= lo) and (s <= hi)
            full.loc[y, mo] = (s + tol >= lo) and (e - tol <= hi)
    return covered, full


@st.cache_data(show_spinner="Checking the full archive…", max_entries=6)
def archive_year_stats(path_str, mtime, aoi_wkt, drop_low, veg_only, viirs_mode, seasonal, min_monthly, calib_end_year=None):
    """Year-verdict stats over the whole cleaned archive, ignoring the date
    slider, so the annual stripes stay meaningful for short windows."""
    arch = archive_area(path_str, mtime, drop_low, veg_only, viirs_mode, seasonal, min_monthly, aoi_wkt, calib_end_year)
    if arch.empty:
        return None
    first_y, last_y = int(arch["year"].min()), int(arch["year"].max())
    years = list(range(first_y, last_y + 1))
    ad0, ad1 = arch["acq_date"].min(), arch["acq_date"].max()

    monthly = arch.groupby(["year", "month"])["weight"].sum()
    pivot = monthly.unstack("month").reindex(index=years, columns=range(1, 13))
    covered, full = _month_masks(pivot, ad0, ad1)
    pivot_cov = pivot.fillna(0).where(covered)
    pivot_full = pivot.fillna(0).where(full)
    med_by_month = pivot_full.median()
    full_years = [y for y in years if full.loc[y].all()]

    abs_year = (
        arch.groupby(["year", "sensor"], observed=True)["weight"]
        .sum().unstack(fill_value=0).reindex(years, fill_value=0)
    )
    annual_total = abs_year.sum(axis=1)
    modis_share = (
        (abs_year["MODIS"] / annual_total)
        if "MODIS" in abs_year
        else pd.Series(0.0, index=annual_total.index)
    )

    latest = arch["acq_date"].max()
    aly, alm, ald = latest.year, latest.month, latest.day
    ytd = None
    past_full = [y for y in full_years if y < aly]
    if aly not in full_years and len(past_full) >= MIN_RATED_YEARS:
        upto = (arch["month"] < alm) | ((arch["month"] == alm) & (arch["acq_date"].dt.day <= ald))
        yb = arch[upto].groupby("year")["weight"].sum()
        ytd = dict(year=aly, cur=float(yb.get(aly, 0.0)),
                   hist=yb.reindex(past_full, fill_value=0.0),
                   label=f"{calendar.month_abbr[alm]} {ald}")

    verdicts = year_verdicts(annual_total, modis_share, pivot, full_years, med_by_month, ytd)
    baseline = float(annual_total.loc[full_years].median()) if len(full_years) >= MIN_RATED_YEARS else None
    return verdicts, baseline, pivot_cov, pivot_full


@st.cache_data(show_spinner="Checking unusual-activity days…", max_entries=6)
def archive_alert_days(path_str, mtime, aoi_wkt, drop_low, veg_only, viirs_mode, seasonal, min_monthly, calib_end_year=None):
    """Days whose activity ran far above the same day-of-year in other years.
    Archive-scoped like archive_year_stats so short windows still get alerts."""
    arch = archive_area(path_str, mtime, drop_low, veg_only, viirs_mode, seasonal, min_monthly, aoi_wkt, calib_end_year)
    if arch.empty:
        return None

    first_y, last_y = int(arch["year"].min()), int(arch["year"].max())
    years = list(range(first_y, last_y + 1))
    ad0, ad1 = arch["acq_date"].min(), arch["acq_date"].max()

    monthly = arch.groupby(["year", "month"])["weight"].sum()
    pivot = monthly.unstack("month").reindex(index=years, columns=range(1, 13))
    _, full = _month_masks(pivot, ad0, ad1)
    full_years = [y for y in years if full.loc[y].all()]
    if len(full_years) < 3:
        return None

    # Plain arrays instead of frame.assign(): no copy of every column on big files
    doy = np.minimum(arch["acq_date"].dt.dayofyear.to_numpy(), 365)
    daily = (
        pd.DataFrame({"year": arch["year"].to_numpy(), "doy": doy, "w": arch["weight"].to_numpy()})
        .groupby(["year", "doy"])["w"]
        .sum()
        .unstack("doy")
        .reindex(index=years, columns=range(1, 366), fill_value=0.0)
    )

    latest = arch["acq_date"].max()
    aly = int(latest.year)
    aly_doy = int(min(latest.dayofyear, 365))
    cand_years = list(full_years)
    if aly not in full_years:
        cand_years.append(aly)

    rows = []
    for y in cand_years:
        others = [o for o in full_years if o != y]
        if not others or y not in daily.index:
            continue
        med = daily.loc[others].median()
        vals = daily.loc[y]
        lim = aly_doy if (y == aly and y not in full_years) else 365
        v, m = vals.iloc[:lim], med.iloc[:lim]
        mask = (v >= 10) & (m > 0) & (v >= 2.0 * m)
        for d in np.nonzero(mask.to_numpy())[0]:
            rows.append(dict(year=y, doy=int(d) + 1,
                             detections=float(v.iloc[d]), usual=float(m.iloc[d])))
    if not rows:
        return None

    out = pd.DataFrame(rows)
    out["date"] = pd.to_datetime("2021-01-01") + pd.to_timedelta(out["doy"] - 1, unit="D")
    out["ratio"] = out["detections"] / out["usual"]
    out["excess"] = out["detections"] - out["usual"]
    out = out.sort_values("excess", ascending=False).head(12)
    out["Year"] = out["year"].astype(int)
    out["Date"] = out["date"].dt.strftime("%d %b") + " " + out["Year"].astype(str)
    out["Detections"] = out["detections"].round(0).astype(int)
    out["Usual for that day"] = out["usual"].round(0).astype(int)
    out["Times usual"] = out["ratio"].round(1).map(lambda r: f"{r:.1f}×")
    return out[["Date", "Detections", "Usual for that day", "Times usual"]]


def year_verdicts(annual_total, modis_share, pivot_cov, full_years, med_by_month, ytd=None):
    years = sorted(int(y) for y in annual_total.index)
    full = [y for y in full_years if y in annual_total.index]
    rated = len(full) >= MIN_RATED_YEARS
    baseline = float(annual_total.loc[full].median()) if rated else None
    has_clim = bool(med_by_month.notna().any()) and float(med_by_month.max()) > 0
    typ_peak = int(med_by_month.idxmax()) if has_clim else None
    clim_total = float(med_by_month.sum()) if has_clim else 0.0

    out, run_dir, run_len, prev = [], 0, 0, None
    for y in years:
        total = float(annual_total.loc[y])
        rec = dict(
            year=y, kind="partial", total=total, ratio=None, level="partial",
            headline="Partial year", detail="", short="not rated", rank=None, n=len(full),
        )

        if ytd is not None and y == ytd["year"] and y not in full:
            hist, cur = ytd["hist"], float(ytd["cur"])
            med = float(hist.median())
            ratio = cur / med if med > 0 else None
            if ratio is None:
                level, yhead = ("more", YEAR_LEVELS[1][3]) if cur > 0 else ("typical", YEAR_LEVELS[2][3])
            else:
                level, _, yhead = level_for(ratio)
            rank = int((hist > cur).sum()) + 1
            rec.update(
                kind="ytd",
                ratio=ratio,
                level=level,
                headline=yhead,
                rank=rank,
                short=(short_text(ratio) + " so far").strip(),
                detail=(
                    f"{fmt(cur)} detections from January 1 to {ytd['label']}, "
                    f"{size_text(ratio, 'the usual for these dates')}. "
                    f"{rank_text(rank, len(hist) + 1, 'years for the same dates')}"
                ),
            )
        elif y in full and rated:
            ratio = total / baseline if baseline > 0 else None
            if ratio is None:
                level, head = ("more", YEAR_LEVELS[1][2]) if total > 0 else ("typical", YEAR_LEVELS[2][2])
            else:
                level, head, _ = level_for(ratio)
            rank = int((annual_total.loc[full] > total).sum()) + 1
            tail = f" ({fmt(baseline)})." if baseline > 0 else "."
            parts = [
                f"{fmt(total)} detections, {size_text(ratio)}{tail}",
                rank_text(rank, len(full), "complete years"),
            ]

            row = pivot_cov.loc[y].astype(float) if y in pivot_cov.index else None
            if row is not None and row.notna().any() and float(row.max()) > 0 and typ_peak is not None:
                pm = int(row.idxmax())
                # Shortest signed month offset on a 12-month circle
                shift = ((pm - typ_peak + 6) % 12) - 6
                if shift == 0:
                    timing = "as usual"
                else:
                    timing = (
                        f"{abs(shift)} month{'s' if abs(shift) > 1 else ''} "
                        f"{'later' if shift > 0 else 'earlier'} than usual"
                    )
                parts.append(f"The season peaked in {calendar.month_name[pm]}, {timing}.")
            if row is not None and has_clim:
                best, best_r = None, 0.0
                for mo in range(1, 13):
                    med, val = med_by_month.get(mo, np.nan), row.get(mo, np.nan)
                    if pd.notna(med) and pd.notna(val) and med > 0 and med >= 0.03 * clim_total:
                        if val / med > best_r:
                            best, best_r = mo, float(val / med)
                if best is not None and best_r >= 1.5:
                    parts.append(f"{calendar.month_name[best]} ran {best_r:.1f}× its usual level.")

            direction = 1 if level in ("more", "much_more") else (-1 if level in ("less", "much_less") else 0)
            if direction != 0 and direction == run_dir and prev == y - 1:
                run_len += 1
            else:
                run_len = 1 if direction != 0 else 0
            run_dir, prev = direction, y
            if run_len >= 3:
                parts.append(
                    f"That is the {ordinal(run_len)} year in a row {'above' if direction > 0 else 'below'} usual."
                )
            if float(modis_share.get(y, 0.0)) > 0.5:
                parts.append("Mostly estimated from scaled MODIS data, so treat the size as approximate.")
            rec.update(
                kind="full",
                ratio=ratio,
                level=level,
                headline=head,
                rank=rank,
                short=short_text(ratio) or "no usual level",
                detail=" ".join(parts),
            )
        else:
            valid = pivot_cov.loc[y].dropna() if y in pivot_cov.index else pd.Series(dtype=float)
            first_m = int(valid.index.min()) if len(valid) else None
            if y in full and not rated:
                rec["detail"] = f"Fewer than {MIN_RATED_YEARS} complete years are loaded, so years are not rated yet."
            elif y == years[0] and first_m and first_m > 1:
                rec["detail"] = f"Data for this year starts in {calendar.month_name[first_m]}, so it is not rated."
            else:
                rec["detail"] = "Only part of this year is covered, so it is not rated."
        out.append(rec)
    return out


def years_summary(vs, region_text, baseline):
    full = [v for v in vs if v["kind"] == "full"]
    if len(full) < MIN_RATED_YEARS or baseline is None:
        return f"Load at least {MIN_RATED_YEARS} complete years of data to rate each year against the usual one."
    hi = max(full, key=lambda v: v["total"])
    lo = min(full, key=lambda v: v["total"])
    above = sum(v["level"] in ("more", "much_more") for v in full)
    below = sum(v["level"] in ("less", "much_less") for v in full)
    text = (
        f"Across {len(full)} complete years, the usual year in {region_text} has {fmt(baseline)} detections. "
        f"{hi['year']} was the heaviest, at {size_text(hi['ratio'])}, and {lo['year']} the quietest, "
        f"at {size_text(lo['ratio'])}. {above} {'year ran' if above == 1 else 'years ran'} above usual "
        f"and {below} below."
    )
    if any(v["year"] < 2012 for v in full):
        text += " Years before 2012 rest on scaled MODIS data, so their sizes are approximate."
    return text


def _arch_span(verdicts, sub) -> int:
    if verdicts:
        return max(v["year"] for v in verdicts) - min(v["year"] for v in verdicts)
    return int(sub["acq_date"].max().year - sub["acq_date"].min().year)


def derive_field_notes(sub: pd.DataFrame, med_by_month: pd.Series, info: dict, verdicts: list, region_text: str, veg_only: bool = True):
    """Synthesize plain-English fire regime clues, diurnal clock stats, and archive records from live data."""
    notes = []
    tot_w = float(sub["weight"].sum())
    if tot_w <= 0:
        return notes

    # 1. Fire regime & likely driver signature (small-fire VIIRS/MODIS jump + seasonal sharpness + spatial clustering)
    clim = med_by_month.fillna(0.0)
    clim_sum = float(clim.sum())
    top2_share = float(clim.nlargest(2).sum() / clim_sum) if clim_sum > 0 else 0.0
    factor = float(info.get("factor", 1.0))

    # Check if there is a distinct secondary peak separated by >= 4 months
    bimodal_pair = None
    if clim_sum > 0:
        m1 = int(clim.idxmax())
        v1 = float(clim.loc[m1])
        if v1 > 0:
            for m2 in range(1, 13):
                dist = min(abs(m2 - m1), 12 - abs(m2 - m1))
                if dist >= 4 and float(clim.loc[m2]) >= 0.45 * v1:
                    bimodal_pair = (calendar.month_name[m1], calendar.month_name[m2])
                    break

    # Spatial concentration on a 0.25-deg grid
    g = pd.DataFrame({
        "la": np.floor(sub["latitude"].to_numpy() * 4) / 4,
        "lo": np.floor(sub["longitude"].to_numpy() * 4) / 4,
        "w": sub["weight"].to_numpy(),
    }).groupby(["la", "lo"])["w"].sum().sort_values(ascending=False)
    top_cells_n = max(1, int(np.ceil(len(g) * 0.10)))
    spatial_conc = float(g.iloc[:top_cells_n].sum() / g.sum()) if len(g) > 0 else 0.0

    # Heuristic only: VIIRS catches tiny burns MODIS misses, so a high factor plus a
    # sharp seasonal window is *consistent with* crop-residue burning, not proof of it.
    if info.get("has_both") and factor >= 3.2 and top2_share >= 0.50:
        driver_tag = "Heuristic: likely crop-residue burning"
        driver_head = "Small, brief fires clustered around harvest windows"
        driver_body = (
            f"VIIRS picks up {factor:.1f}× more hotspots here than 1 km MODIS, and {top2_share * 100:.0f}% "
            f"of typical annual burning lands in just two peak months — a pattern consistent with "
            f"post-harvest agricultural stubble clearing, though other small-fire regimes can look similar."
        )
    elif bimodal_pair is not None:
        driver_tag = "Two-season burn cycle"
        driver_head = f"Twin activity peaks in {bimodal_pair[0]} and {bimodal_pair[1]}"
        driver_body = (
            f"Instead of a single dry-season spike, burning rises twice a year—typically reflecting "
            f"two distinct crop harvest rotations or split rainfall regimes across {region_text}."
        )
    elif info.get("has_both") and factor >= 2.7:
        driver_tag = "Small-scale & fragmented fires"
        driver_head = "Dominated by small burns below MODIS resolution"
        driver_body = (
            f"With a {factor:.1f}× calibration jump between MODIS and VIIRS, most detections here come from "
            f"small, fragmented burns—common in rotational farming, pasture maintenance, and mosaic landscapes."
        )
    elif top2_share >= 0.62:
        driver_tag = "Tight dry-season fire regime"
        driver_head = f"{top2_share * 100:.0f}% of burning happens in two peak months"
        driver_body = (
            f"Activity stays quiet most of the year before surging sharply once vegetation dries out. "
            f"In landscapes like this, year-to-year swings usually track rainfall deficits and fuel dryness."
        )
    else:
        driver_tag = "Broad seasonal regime"
        conc_txt = (
            f"concentrated heavily in a few local belts ({spatial_conc * 100:.0f}% of activity in 10% of active cells)"
            if spatial_conc >= 0.55
            else "spread widely across the landscape"
        )
        driver_head = "Burning stretches across multiple months"
        driver_body = (
            f"Detections in {region_text} follow a gradual seasonal curve rather than a single brief spike, "
            f"and hotspots are {conc_txt}."
        )
    notes.append(dict(key="regime", tag=driver_tag, head=driver_head, body=driver_body))

    # 2. Local solar clock (daytime vs overnight burning)
    lh = sub["local_hour"].to_numpy()
    valid_lh = lh >= 0
    if valid_lh.any():
        hrs = lh[valid_lh]
        wts = sub["weight"].to_numpy()[valid_lh]
        by_hr = np.bincount(hrs, weights=wts, minlength=24)
        peak_hr = int(np.argmax(by_hr))
        day_share = float(by_hr[6:18].sum() / by_hr.sum())
        night_share = 1.0 - day_share
        # This histogram mostly reflects fixed satellite overpass times, not fire behaviour.
        if night_share >= 0.28:
            clock_tag = "Overpass diagnostic: night-weighted"
            clock_head = f"{night_share * 100:.0f}% of weight sits in the 18:00–06:00 window"
            clock_body = (
                f"MODIS and VIIRS only observe at fixed sun-synchronous times (~10:30/13:30 and "
                f"~22:30/01:30 local), so this mostly tracks which overpasses see more fire, not when "
                f"fires actually burn. Treat night weighting as a sensor-geometry artefact."
            )
        else:
            clock_tag = "Overpass diagnostic: day-weighted"
            clock_head = f"{day_share * 100:.0f}% of weight sits in the 06:00–18:00 window"
            clock_body = (
                f"As with the night-weighted case, the 06:00–18:00 share largely reflects the fixed "
                f"afternoon overpass schedule of the constellation rather than real diurnal fire behaviour."
            )
        notes.append(dict(key="clock", tag=clock_tag, head=clock_head, body=clock_body))

    # 3. Single-day archive spike & multi-year streaks
    daily_totals = sub.groupby("acq_date")["weight"].sum()
    if len(daily_totals) > 0:
        busiest_day = daily_totals.idxmax()
        busiest_val = float(daily_totals.max())
        full_v = [v for v in verdicts if v["kind"] == "full"]
        streak_txt = ""
        if len(full_v) >= 4:
            # Longest consecutive run above or below median
            best_len, best_dir = 0, ""
            cur_len, cur_dir = 0, ""
            for v in full_v:
                d = "above" if v["level"] in ("more", "much_more") else ("below" if v["level"] in ("less", "much_less") else "")
                if d and d == cur_dir:
                    cur_len += 1
                else:
                    cur_len = 1 if d else 0
                    cur_dir = d
                if cur_len > best_len:
                    best_len, best_dir = cur_len, cur_dir
            if best_len >= 3:
                streak_txt = f" The longest multi-year run in the archive is {best_len} consecutive years {best_dir} the median."
        notes.append(
            dict(
                key="record",
                tag="Archive extreme",
                head=f"Single busiest day: {busiest_day:%d %b %Y}",
                body=(
                    f"Satellites logged {fmt(busiest_val)} VIIRS-equivalent detections in a single 24-hour UTC window "
                    f"on {busiest_day:%B %d, %Y}.{streak_txt}"
                ),
            )
        )

    # 4. Orbital & sensor physics tidbit
    flags = info.get("flags", {})
    n_nonveg = int(flags.get("n_nonveg_total", 0))
    first_seen = info.get("first_seen", {})
    if veg_only and n_nonveg > 0:
        orb_tag = "Static heat masked"
        orb_head = f"{fmt(n_nonveg)} non-vegetation heat sources filtered out"
        orb_body = (
            f"NASA's FIRMS classifier flagged {fmt(n_nonveg)} static thermal anomalies in this archive "
            f"(gas flares, cement kilns, smelters, or volcanic vents); the vegetation-only filter removed them."
        )
    elif "Terra" in first_seen and "SNPP" in first_seen:
        orb_tag = "Orbital handoff"
        orb_head = f"{_arch_span(verdicts, sub)}+ years bridged across {len(first_seen)} spacecraft"
        orb_body = (
            f"NASA Terra began logging hotspots here in {first_seen['Terra']:%b %Y}, joined by Aqua in "
            f"{first_seen.get('Aqua', first_seen['Terra']):%b %Y}, before Suomi-NPP VIIRS took over in "
            f"{first_seen['SNPP']:%b %Y} at 375 m resolution."
        )
    else:
        lat_mid = float(sub["latitude"].mean())
        hemi = "Northern" if lat_mid >= 0 else "Southern"
        orb_tag = "Orbital geometry"
        orb_head = f"Sun-synchronous passes at {abs(lat_mid):.1f}° {'N' if lat_mid >= 0 else 'S'}"
        orb_body = (
            f"Polar-orbiting MODIS and VIIRS instruments cross this {hemi}-Hemisphere latitude on fixed "
            f"sun-synchronous schedules (Terra ~10:30/22:30, Aqua & VIIRS ~13:30/01:30 local), capturing "
            f"active flame fronts from 700+ km up."
        )
    notes.append(dict(key="orbital", tag=orb_tag, head=orb_head, body=orb_body))
    return notes


@st.cache_data(show_spinner=False, max_entries=32)
def _area_km2_from_wkt(wkt_str):
    return polygon_area_km2(shapely_wkt.loads(wkt_str))


def polygon_area_km2(poly) -> float:
    try:
        return float(gpd.GeoSeries([poly], crs="EPSG:4326").to_crs("EPSG:6933").area.iloc[0] / 1e6)
    except Exception:
        return float("nan")


@st.cache_resource(show_spinner=False)
def load_regions():
    # cache_resource hands back the same objects every rerun; cache_data would
    # unpickle ~250 geometries on each click.
    world = gpd.read_file(NE_PATH)
    name_col = next(c for c in ("NAME", "name", "NAME_EN", "ADMIN") if c in world.columns)
    regs = {}
    geoms_wkb = {}
    for name, geom in zip(world[name_col], world.geometry):
        if geom is None or geom.is_empty:
            continue
        key = str(name).lower()
        minx, miny, maxx, maxy = geom.bounds
        regs[key] = (miny, maxy, minx, maxx)
        geoms_wkb[key] = geom.wkb

    canon = {}
    for alias, target in ALIASES.items():
        if target in regs:
            canon[alias] = target
            regs.setdefault(alias, regs[target])
            if target in geoms_wkb:
                geoms_wkb.setdefault(alias, geoms_wkb[target])
    for name, bbox in MANUAL_REGIONS.items():
        regs.setdefault(name, bbox)
    regs.update(OVERRIDES)
    return regs, canon, geoms_wkb


def slug(key: str, canon: dict) -> str:
    s = unicodedata.normalize("NFKD", canon.get(key, key)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def data_stems() -> set:
    if not DATA_DIR.exists():
        return set()
    return {p.stem for p in DATA_DIR.iterdir() if p.is_file() and p.suffix.lower() in (".csv", ".parquet")}


def find_data_file(key: str, canon: dict):
    for stem in (slug(key, canon), key.replace(" ", "_")):
        for ext in (".parquet", ".csv"):
            p = DATA_DIR / f"{stem}{ext}"
            if p.exists():
                return p
    return None


_PLOT_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters


def show(fig, key):
    # Hide the hover-only mode bar and prevent Plotly from adding a logo.
    # Streamlit still resizes the chart to its container.
    chart_config = {"displayModeBar": False, "displaylogo": False, "responsive": True}
    if _PLOT_HAS_WIDTH:
        st.plotly_chart(fig, width="stretch", key=key, config=chart_config)
    else:
        st.plotly_chart(fig, use_container_width=True, key=key, config=chart_config)


def tidy(fig, title, height=380):
    fig.update_layout(
        title=dict(
            text=title,
            x=0,
            xanchor="left",
            y=0.98,
            yanchor="top",
            yref="container",
            font=dict(size=14, color="#e0e0e0"),
        ),
        height=height,
        margin=dict(l=6, r=6, t=82, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            x=0,
            xanchor="left",
            y=1.0,
            yanchor="bottom",
            title=None,
            font=dict(size=11, color="#b8b8b8"),
        ),
        hoverlabel=dict(
            bgcolor="#1e1e1e",
            bordercolor="rgba(244,240,230,0.28)",
            font=dict(size=12, family=FONT_PLOT, color="#e0e0e0"),
        ),
        font=dict(family=FONT_PLOT, size=12, color="#b8b8b8"),
    )
    fig.update_xaxes(
        showgrid=False,
        automargin=True,
        linecolor="rgba(244,240,230,0.16)",
        tickfont=dict(color="#8f8f8f"),
    )
    fig.update_yaxes(
        gridcolor="rgba(244,240,230,0.09)",
        zeroline=False,
        automargin=True,
        tickfont=dict(color="#8f8f8f"),
    )
    return fig


FIRE_CMAP = colors.LinearSegmentedColormap.from_list(
    "fire_years", [(0.0, "#3E64B0"), (0.5, "#2A3441"), (0.78, "#E8590C"), (1.0, "#FFC078")]
)


def stripe_color(ratio):
    t = 0.5 + np.log2(max(float(ratio), 0.05)) / 2.4
    return colors.to_hex(FIRE_CMAP(float(np.clip(t, 0.0, 1.0))))


def render_stripes(vs, title="Every year at a glance", active_year=None):
    if not vs:
        return
    cells = []
    for v in vs:
        bg = stripe_color(v["ratio"]) if v["ratio"] is not None else "#21241f"
        tip = escape(f"{v['year']}: {v['headline']}. {v['short']}", quote=True)
        cls = "stripe active" if (active_year is not None and v["year"] == active_year) else "stripe"
        cells.append(f'<div class="{cls}" title="{tip}" style="background:{bg}"></div>')

    swatches = "".join(
        f'<span style="background:{stripe_color(r)}"></span>'
        for r in (0.45, 0.72, 1.0, 1.4, 2.1)
    )
    mid_html = f"<span>{vs[len(vs) // 2]['year']}</span>" if len(vs) >= 8 else ""
    st.markdown(
        f'<div class="stripes-head">'
        f'<span class="stripes-title">{escape(title)}</span>'
        f'<span class="stripes-key"><span>Quieter</span>'
        f'<span class="stripes-swatches">{swatches}</span>'
        f'<span>Heavier</span></span></div>'
        f'<div class="stripes">{"".join(cells)}</div>'
        f'<div class="stripe-axis"><span>{vs[0]["year"]}</span>{mid_html}<span>{vs[-1]["year"]}</span></div>',
        unsafe_allow_html=True,
    )


@st.cache_data(max_entries=6)
def to_csv(key, _df):
    out = _df.drop(columns=["year", "month", "ym", "local_hour"], errors="ignore").copy()
    out["acq_date"] = out["acq_date"].dt.strftime("%Y-%m-%d")
    out = out.rename(columns={"weight": "viirs_equiv_weight"})
    return out.to_csv(index=False).encode()


ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services"
TILES = {
    "Dark": dict(
        tiles=f"{ESRI}/Canvas/World_Dark_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}",
        attr="Tiles © Esri — Esri, HERE, Garmin, © OpenStreetMap contributors",
        native=16,
    ),
    "Light": dict(
        tiles=f"{ESRI}/Canvas/World_Light_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}",
        attr="Tiles © Esri — Esri, HERE, Garmin, © OpenStreetMap contributors",
        native=16,
    ),
    "Streets": dict(
        tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr="© OpenStreetMap contributors",
        native=19,
    ),
    "Satellite": dict(
        tiles=f"{ESRI}/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}",
        attr="Tiles © Esri — Maxar, Earthstar Geographics",
        native=19,
    ),
    "Blank (offline)": None,
}

MAP_LEGEND_STYLE = (
    "position:fixed;bottom:24px;left:12px;z-index:9999;"
    "background:rgba(12,13,11,0.92);backdrop-filter:blur(6px);"
    "border:1px solid rgba(244,240,230,0.22);color:#e0e0e0;"
    "padding:7px 11px;border-radius:3px;"
    "font:11.5px/1.4 'JetBrains Mono',ui-monospace,monospace;"
    "box-shadow:0 2px 10px rgba(0,0,0,0.35);"
)


MAP_FIX_JS = '''
(function () {
  if (!window.L || !L.Map || window.__burnFix) return;
  window.__burnFix = true;
  var all = [];
  // every Leaflet map created on this page registers itself (no reliance on globals)
  L.Map.addInitHook(function () { all.push(this); });
  // remember the bounds each map was asked to fit, so they can be re-applied once the
  // frame has its final size (the first fit often runs while the frame is still narrow)
  var _fb = L.Map.prototype.fitBounds;
  L.Map.prototype.fitBounds = function (b, o) { this.__fit = [b, o]; return _fb.call(this, b, o); };

  function watch(m) {
    if (m.__watched) return;
    m.__watched = true;
    var c = m.getContainer();
    ['pointerdown', 'wheel', 'touchstart', 'keydown'].forEach(function (ev) {
      c.addEventListener(ev, function () { m.__touched = true; }, { passive: true });
    });
  }
  function limit(m) {
    // never zoom out past the point where the world no longer fills the frame
    var z = m.getBoundsZoom([[-85.06, -180], [85.06, 180]], true);
    z = Math.max(z, 2);
    m.setMinZoom(z);
    if (m.getZoom() < z) m.setZoom(z);
  }
  function fix() {
    all.forEach(function (m) {
      try {
        watch(m);
        m.invalidateSize();
        limit(m);
        // re-fit to the country/area, but never fight a user who already panned or zoomed
        if (m.__fit && !m.__touched) m.fitBounds(m.__fit[0], m.__fit[1]);
      } catch (e) {}
    });
  }
  // Coalesce resize notifications so multiple layout changes trigger one map refresh.
  var pending = false;
  function scheduleFix() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(function () { pending = false; fix(); });
  }
  [80, 300, 900, 1400].forEach(function (t) { setTimeout(scheduleFix, t); });
  window.addEventListener('load', scheduleFix);
  window.addEventListener('resize', scheduleFix, { passive: true });
  if (window.ResizeObserver) new ResizeObserver(scheduleFix).observe(document.documentElement);

  var bad = 0, banner = null;
  document.addEventListener('error', function (e) {
    var t = e.target;
    if (!t || !t.className || String(t.className).indexOf('leaflet-tile') < 0) return;
    bad += 1;
    if (bad >= 4 && !banner) {
      banner = document.createElement('div');
      banner.textContent = 'Base map tiles could not be loaded (network or provider).';
      banner.style.cssText = 'position:fixed;top:8px;left:50%;transform:translateX(-50%);z-index:99999;' +
        'background:rgba(12,13,11,.92);color:#ecc063;border:1px solid rgba(236,192,99,.5);' +
        'padding:5px 10px;border-radius:4px;font:12px sans-serif;';
      document.body.appendChild(banner);
    }
  }, true);
})();
'''


def base_map(style: str) -> folium.Map:
    m = folium.Map(
        location=[8, 15],
        zoom_start=2.5,
        control_scale=True,
        prefer_canvas=True,
        tiles=None,
        # 2.5: at zoom 2 the world is only 1024 px wide, which leaves empty bars on
        # either side of any frame wider than that.
        min_zoom=2.5,
        max_zoom=18,
        # Keep the viewport inside the world so panning can't drift into the
        # grey void left of/right of the dateline.
        max_bounds=[[-85.06, -180.0], [85.06, 180.0]],
        max_bounds_viscosity=1.0,
        zoom_snap=0.25,
    )
    cfg = TILES[style]
    # Dark canvas behind tiles on every style: the iframe shows this while
    # Leaflet and tiles are still loading instead of a white flash.
    m.get_root().html.add_child(
        folium.Element("<style>.leaflet-container{background:#121212!important}</style>")
    )
    if cfg:
        folium.TileLayer(tiles=cfg["tiles"], attr=cfg["attr"], name=style, max_zoom=18,
                         max_native_zoom=cfg.get("native", 16), no_wrap=True,
                         # no_wrap alone still requests tiles beyond the dateline (Esri answers
                         # with grey "Map data not available"); bounds stops that.
                         bounds=[[-85.06, -180.0], [85.06, 180.0]]).add_to(m)
    # Re-measure the map once the iframe has its final size, otherwise Leaflet only
    # requests tiles for the small area it first saw (blank / half-loaded base maps).
    # Must go in the script section: st_folium runs that, but does not execute <script>
    # tags placed in the html section.
    m.get_root().script.add_child(folium.Element(MAP_FIX_JS))
    return m


def _set_view(m, south, west, north, east, width_px, height_px, pad=30):
    """Centre and zoom a map on a bounding box, computed here rather than with
    fit_bounds in the browser (which measured the frame before it reached its final
    width and cropped countries). width_px is a conservative guess of the frame width."""
    def merc(lat):
        lat = float(np.clip(lat, -85.05, 85.05))
        return float(np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)))

    dx = max(float(east) - float(west), 1e-4) / 360.0
    dy = max(merc(north) - merc(south), 1e-5) / (2 * np.pi)
    aw, ah = max(width_px - 2 * pad, 80), max(height_px - 2 * pad, 80)
    z = min(np.log2(aw / (256.0 * dx)), np.log2(ah / (256.0 * dy)))
    z = float(np.floor(np.clip(z, 2.5, 16.0) * 4) / 4)
    cy = (merc(north) + merc(south)) / 2
    lat = float(np.degrees(2 * np.arctan(np.exp(cy)) - np.pi / 2))
    m.location = [lat, (float(west) + float(east)) / 2]
    m.options["zoom"] = z
    if hasattr(m, "zoom_start"):  # older folium versions
        m.zoom_start = z


def _group_codes(series: pd.Series) -> np.ndarray:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series.cat.codes.to_numpy()
    return pd.factorize(series)[0]


def _point_feature(la, lo, color, tip, details=None):
    properties = {"color": color, "tip": tip}
    if details:
        properties.update(details)
    return {
        "type": "Feature",
        "properties": properties,
        "geometry": {"type": "Point", "coordinates": [lo, la]},
    }


FIRE_POPUP_FIELDS = ["tip"]
FIRE_POPUP_ALIASES = ["Fire detection"]


FIRE_POINT_TOOLTIP_JS = folium.utilities.JsCode("""function(feature, layer) {
    var p = (feature && feature.properties) ? feature.properties : {};
    if (p.tip !== undefined && p.tip !== null) {
        var content = String(p.tip);
        if (p.point_id !== undefined && p.point_id !== null) {
            content += '<span style=\"display:none\">FIRE_POINT_ID:' + String(p.point_id) + '</span>';
        }
        layer.bindTooltip(content, {sticky: false});
    }
}""")


def _add_point_layer(group, feats, opacity, popup_fields=None, popup_aliases=None):
    """One GeoJSON layer instead of thousands of separate Leaflet marker objects:
    far less HTML/JS to build, ship and parse on every map redraw."""
    fields = popup_fields or ["tip"]
    popup_kwargs = {"fields": fields, "labels": True, "max_width": 360}
    if popup_aliases:
        popup_kwargs["aliases"] = popup_aliases
    layer_kwargs = {}
    if popup_fields:
        # Static text tooltip carries a hidden point ID. The browser displays only
        # the normal text, while Streamlit can resolve the exact sampled row.
        layer_kwargs["on_each_feature"] = FIRE_POINT_TOOLTIP_JS
    else:
        layer_kwargs["tooltip"] = folium.GeoJsonTooltip(fields=["tip"], labels=False, sticky=False)
    folium.GeoJson(
        {"type": "FeatureCollection", "features": feats},
        marker=folium.CircleMarker(radius=4, weight=1, color="#ffffff", fill=True),
        style_function=lambda f: {
            "color": f["properties"]["color"],
            "fillColor": f["properties"]["color"],
            "weight": 0,
            "fillOpacity": opacity,
        },
        popup=folium.GeoJsonPopup(**popup_kwargs),
        **layer_kwargs,
    ).add_to(group)

def _sample_points_raw(sub, color_by, max_points):
    """Pick the displayed sample by array position before touching the frame."""
    lh = sub["local_hour"].to_numpy()
    if color_by == "solar":
        ok = lh >= 0
        group = np.where((lh >= 6) & (lh < 18), 0, 1)
    else:
        ok = np.ones(len(sub), dtype=bool)
        group = _group_codes(sub["sensor"])

    idx_all = np.nonzero(ok)[0]
    n_all = int(len(idx_all))
    if n_all == 0:
        return 0, None
    g_all = group[idx_all]
    groups = np.unique(g_all)
    per = max(1, max_points // len(groups))
    rng = np.random.default_rng(0)
    picks = []
    for g in groups:
        ids = idx_all[g_all == g]
        if len(ids) > per:
            ids = rng.choice(ids, per, replace=False)
        picks.append(ids)
    sel = np.sort(np.concatenate(picks))

    # Keep only the small, already-sampled set used by the map. The same rows
    # back the click inspector, so clicking a dot never scans the full archive.
    detail_cols = [
        "latitude", "longitude", "acq_date", "sensor", "platform",
        "weight", "local_hour", "frp", "firms_type",
    ]
    pts = sub.iloc[sel][[c for c in detail_cols if c in sub.columns]].copy()
    pts["sensor"] = pts["sensor"].astype(str)
    pts["platform"] = pts["platform"].astype(str)
    return n_all, pts


@st.cache_data(show_spinner=False, max_entries=24)
def _sample_points(cache_key, color_by, max_points, _sub):
    """The ~1,200 displayed detections for one map window. The sample is deterministic,
    so it can be cached on (selection, month/year filter) instead of re-sampled on every
    click."""
    return _sample_points_raw(_sub, color_by, max_points)


def add_points(m, sub, color_by="sensor", max_points=1200, cache_key=None):
    if cache_key is not None:
        n_all, pts = _sample_points(cache_key, color_by, max_points, sub)
    else:
        n_all, pts = _sample_points_raw(sub, color_by, max_points)
    if n_all == 0:
        return 0, 0, None
    dates = pts["acq_date"].dt.strftime("%Y-%m-%d").tolist()
    layer_grp = folium.FeatureGroup(name="Detections")

    if color_by == "solar":
        tod_colors = {"Daytime (06–18h)": DAY_COLOR, "Overnight (18–06h)": NIGHT_COLOR}
        tods = np.where((pts["local_hour"] >= 6) & (pts["local_hour"] < 18), "Daytime (06–18h)", "Overnight (18–06h)")
        frp_values = pts["frp"].to_numpy(dtype=float) if "frp" in pts else np.full(len(pts), np.nan)
        weights = pts["weight"].to_numpy(dtype=float)
        platforms = pts["platform"].tolist() if "platform" in pts else ["UNKNOWN"] * len(pts)
        feats = []
        for point_id, (la, lo, d, sn, pl, lh_, td, frp_, wt) in enumerate(zip(
            pts["latitude"], pts["longitude"], dates, pts["sensor"], platforms,
            pts["local_hour"], tods, frp_values, weights,
        )):
            tip = (
                f"Fire detection · {d} · {sn} · approx. {int(lh_):02d}:00 local solar time · {td} · "
                f"{f'FRP {frp_:,.1f} MW' if np.isfinite(frp_) and frp_ > 0 else 'FRP unavailable'} · "
                f"VIIRS-equivalent weight {wt:.3f}"
            )
            feats.append(_point_feature(float(la), float(lo), tod_colors[td], tip, {"point_id": point_id}))
        _add_point_layer(layer_grp, feats, 0.68, FIRE_POPUP_FIELDS, FIRE_POPUP_ALIASES)
        layer_grp.add_to(m)
        items = "&nbsp;&nbsp;".join(
            f'<span style="display:inline-flex;align-items:center;gap:5px;">'
            f'<span style="width:8px;height:8px;border-radius:50%;background:{c};display:inline-block;"></span>'
            f"{lbl}</span>"
            for lbl, c in tod_colors.items()
        )
        m.get_root().html.add_child(folium.Element(f'<div style="{MAP_LEGEND_STYLE}">{items}</div>'))
    else:
        frp_values = pts["frp"].to_numpy(dtype=float) if "frp" in pts else np.full(len(pts), np.nan)
        weights = pts["weight"].to_numpy(dtype=float)
        feats = []
        for point_id, (la, lo, d, sn, pl, frp_, wt) in enumerate(zip(
            pts["latitude"], pts["longitude"], dates, pts["sensor"], pts["platform"],
            frp_values, weights,
        )):
            tip = (
                f"Fire detection · {d} · {sn}{f' ({pl})' if pl and pl != 'UNKNOWN' else ''} · "
                f"{f'FRP {frp_:,.1f} MW' if np.isfinite(frp_) and frp_ > 0 else 'FRP unavailable'} · "
                f"VIIRS-equivalent weight {wt:.3f}"
            )
            feats.append(_point_feature(float(la), float(lo), SENSOR_COLORS.get(sn, OTHER_COLOR), tip, {"point_id": point_id}))
        _add_point_layer(layer_grp, feats, 0.65, FIRE_POPUP_FIELDS, FIRE_POPUP_ALIASES)
        layer_grp.add_to(m)
        present = [sn for sn in ("MODIS", "VIIRS") if sn in set(pts["sensor"])] or sorted(set(pts["sensor"]))
        items = "&nbsp;&nbsp;".join(
            f'<span style="display:inline-flex;align-items:center;gap:5px;">'
            f'<span style="width:8px;height:8px;border-radius:50%;background:{SENSOR_COLORS.get(sn, OTHER_COLOR)};display:inline-block;"></span>'
            f"{sn}</span>"
            for sn in present
        )
        m.get_root().html.add_child(folium.Element(f'<div style="{MAP_LEGEND_STYLE}">{items}</div>'))

    return n_all, len(pts), pts


def _grid(df, c, value_col="weight", denom=1.0):
    g = pd.DataFrame({
        "glat": np.floor(df["latitude"].to_numpy() / c) * c + c / 2,
        "glon": np.floor(df["longitude"].to_numpy() / c) * c + c / 2,
        "w": df[value_col].to_numpy() / denom,
    })
    return g.groupby(["glat", "glon"], as_index=False)["w"].sum()


def _cell_feature(la, lo, h, props):
    return {
        "type": "Feature",
        "properties": props,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[lo - h, la - h], [lo + h, la - h], [lo + h, la + h], [lo - h, la + h], [lo - h, la - h]]],
        },
    }


def _frame_sig(df):
    return (len(df), round(float(df["weight"].sum()), 3),
            str(df["acq_date"].min()), str(df["acq_date"].max()))


def _density_grid_raw(sub):
    cell = 0.05
    grid = _grid(sub, cell)
    while len(grid) > 1200 and cell < 5:
        cell *= 2
        grid = _grid(sub, cell)
    return cell, grid


@st.cache_data(show_spinner=False, max_entries=16)
def _density_grid(cache_key, _sub):
    """Density grid for one map window. Keyed on (selection, month/year filter), not on
    a scan of the frame; shared across sessions and survives page reloads."""
    return _density_grid_raw(_sub)


def _change_grid_raw(sub, recent, base):
    cell = 0.1
    while True:
        gr = _grid(sub[sub["year"].isin(recent)], cell, denom=len(recent))
        gb = _grid(sub[sub["year"].isin(base)], cell, denom=len(base))
        mg = gr.merge(gb, on=["glat", "glon"], how="outer", suffixes=("_r", "_b")).fillna(0)
        if len(mg) <= 1200 or cell >= 5:
            break
        cell *= 2
    mg["d"] = mg["w_r"] - mg["w_b"]
    lim = max(float(np.percentile(np.abs(mg["d"]), 98)), 0.5)
    mg = mg[mg["d"].abs() >= 0.05 * lim]
    return cell, lim, mg


@st.cache_data(show_spinner=False, max_entries=8)
def _change_grid(cache_key, recent, base, _sub):
    return _change_grid_raw(_sub, recent, base)


def add_density(m, sub, cache_key=None):
    cell, grid = _density_grid(cache_key, sub) if cache_key is not None else _density_grid_raw(sub)
    vmin = max(float(grid["w"].min()), 0.1)
    vmax = max(float(grid["w"].max()), vmin * 1.5)
    norm = colors.LogNorm(vmin=vmin, vmax=vmax, clip=True)
    cmap = colormaps["YlOrRd"]
    feats = [
        _cell_feature(
            la, lo, cell / 2,
            {"count": round(float(w)), "color": colors.to_hex(cmap(0.2 + 0.8 * norm(w)))},
        )
        for la, lo, w in zip(grid["glat"], grid["glon"], grid["w"])
    ]
    folium.GeoJson(
        {"type": "FeatureCollection", "features": feats},
        style_function=lambda f: {"fillColor": f["properties"]["color"], "fillOpacity": 0.70, "weight": 0},
        tooltip=folium.GeoJsonTooltip(fields=["count"], aliases=["Detections (VIIRS-eq.)"]),
    ).add_to(m)

    max_val = int(round(grid["w"].max()))
    ramp_cols = [colors.to_hex(cmap(t)) for t in np.linspace(0.2, 1.0, 6)]
    grad = f"linear-gradient(90deg, {', '.join(ramp_cols)})"
    m.get_root().html.add_child(
        folium.Element(
            f'<div style="{MAP_LEGEND_STYLE}">'
            f'<div style="color:#8f8f8f;font-size:10px;margin-bottom:4px;">VIIRS-EQ. DENSITY ({cell:g}° CELL)</div>'
            f'<div style="display:flex;align-items:center;gap:8px;">'
            f"<span>Low</span>"
            f'<span style="width:92px;height:7px;border-radius:2px;background:{grad};display:inline-block;"></span>'
            f"<span>{max_val:,}</span>"
            f"</div></div>"
        )
    )
    return cell, max_val


def add_change(m, sub, recent, base, cache_key=None):
    if cache_key is not None:
        cell, lim, mg = _change_grid(cache_key, tuple(recent), tuple(base), sub)
    else:
        cell, lim, mg = _change_grid_raw(sub, tuple(recent), tuple(base))
    norm = colors.Normalize(vmin=-lim, vmax=lim, clip=True)
    # Purple = fewer fires than baseline, orange = more
    cmap = colormaps["PuOr_r"]
    feats = [
        _cell_feature(
            la, lo, cell / 2,
            {
                "change": round(float(d), 1),
                "recent": round(float(r), 1),
                "baseline": round(float(b), 1),
                "color": colors.to_hex(cmap(norm(d))),
            },
        )
        for la, lo, d, r, b in zip(mg["glat"], mg["glon"], mg["d"], mg["w_r"], mg["w_b"])
    ]
    folium.GeoJson(
        {"type": "FeatureCollection", "features": feats},
        style_function=lambda f: {"fillColor": f["properties"]["color"], "fillOpacity": 0.72, "weight": 0},
        tooltip=folium.GeoJsonTooltip(
            fields=["change", "recent", "baseline"],
            aliases=["Change / yr", "Recent / yr", "Baseline / yr"],
        ),
    ).add_to(m)

    ramp_cols = [colors.to_hex(cmap(t)) for t in np.linspace(0.05, 0.95, 7)]
    grad = f"linear-gradient(90deg, {', '.join(ramp_cols)})"
    m.get_root().html.add_child(
        folium.Element(
            f'<div style="{MAP_LEGEND_STYLE}">'
            f'<div style="color:#8f8f8f;font-size:10px;margin-bottom:4px;">ANNUAL CHANGE VS BASELINE</div>'
            f'<div style="display:flex;align-items:center;gap:8px;">'
            f"<span>−{lim:,.0f}</span>"
            f'<span style="width:92px;height:7px;border-radius:2px;background:{grad};display:inline-block;"></span>'
            f"<span>+{lim:,.0f}/yr</span>"
            f"</div></div>"
        )
    )
    return cell, lim


ATTRIBUTION_FIX = (
    "<style>.leaflet-control-attribution{background:rgba(12,13,11,.85)!important;"
    "color:#8f8f8f!important;font-size:10px;border-top-left-radius:3px}"
    ".leaflet-control-attribution a{color:#8f8f8f!important}</style>"
)


# ---- Source classification and the heavier per-section tables ----------------
SRC_CLASSES = [
    "Vegetation / agricultural (unresolved)",
    "Industrial / static source",
    "Non-vegetation (FIRMS type)",
]
SRC_COLORS = {
    "Vegetation / agricultural (unresolved)": "#f06428",
    "Industrial / static source": "#7a8ba8",
    "Non-vegetation (FIRMS type)": "#5b564f",
}


def source_class_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate detections into fire-source classes at ~1 km cell level.

    Deliberately conservative: only persistent year-round recurring cells
    (gas flares, industrial stacks) are split out as 'Industrial / static'.
    Everything else stays 'Vegetation / agricultural (unresolved)' because
    FIRMS alone cannot separate field burning from wildfire without a
    land-cover join.
    """
    ft_col = df["firms_type"].to_numpy() if "firms_type" in df else np.full(len(df), np.nan)
    # Integer cell id: far cheaper than building two strings per row
    cell_id = (
        np.round(df["latitude"].to_numpy(float) * 100).astype("int64") * 100000
        + np.round(df["longitude"].to_numpy(float) * 100).astype("int64")
    )
    work = pd.DataFrame({
        "cell": cell_id,
        "date": df["acq_date"].to_numpy(),
        "month": df["month"].to_numpy(),
        "year": df["year"].to_numpy(),
        "w": df["weight"].to_numpy(),
        "ft": ft_col,
    })
    cell = work.groupby("cell", sort=False).agg(
        days=("date", "nunique"),
        months=("month", "nunique"),
        years=("year", "nunique"),
        n=("w", "size"),
        w=("w", "sum"),
        ft=("ft", "first"),
    )

    span_days = max((df["acq_date"].max() - df["acq_date"].min()).days, 1)

    cls = pd.Series("Vegetation / agricultural (unresolved)", index=cell.index, dtype=object)
    ft = cell["ft"]
    for code, name in ((1.0, "Volcano (FIRMS type 1)"), (2.0, "Industrial / static (FIRMS type 2)"),
                       (3.0, "Offshore (FIRMS type 3)")):
        cls[ft == code] = name
    # Fires on most days across many months and years => fixed industrial/flaring source
    persistent = ((cell["days"] >= 15) & (cell["months"] >= 8) & (cell["years"] >= 3)
                  & (cell["days"] >= 0.15 * span_days))
    cls[persistent & (cls == "Vegetation / agricultural (unresolved)")] = "Industrial / static source"
    cell["cls"] = cls

    return (cell.groupby("cls")
            .agg(detections=("n", "sum"), viirs_eq=("w", "sum"))
            .reset_index())


@st.cache_data(show_spinner="Classifying fire sources…", max_entries=6)
def source_summary(skey):
    return source_class_summary(get_sub(*skey))


@st.cache_data(show_spinner=False, max_entries=6)
def hour_profile(skey):
    """Weighted detections by local solar hour and sensor (None without acq_time)."""
    sub = get_sub(*skey)
    lh = sub["local_hour"].to_numpy()
    ok = lh >= 0
    if not ok.any():
        return None
    cats = list(sub["sensor"].cat.categories) if isinstance(sub["sensor"].dtype, pd.CategoricalDtype) else None
    codes = _group_codes(sub["sensor"])
    frame = pd.DataFrame({"hour": lh[ok], "code": codes[ok], "w": sub["weight"].to_numpy()[ok]})
    piv = frame.groupby(["hour", "code"])["w"].sum().unstack(fill_value=0.0)
    if cats is not None:
        piv.columns = [str(cats[c]) if 0 <= c < len(cats) else "UNKNOWN" for c in piv.columns]
    return piv.reindex(index=range(24), fill_value=0.0)


@st.cache_data(show_spinner=False, max_entries=6)
def cumulative_daily(skey, years):
    """Cumulative weighted detections by day of year, one row per year."""
    sub = get_sub(*skey)
    doy = np.minimum(sub["acq_date"].dt.dayofyear.to_numpy(), 365)
    d = pd.DataFrame({"year": sub["year"].to_numpy(), "doy": doy, "w": sub["weight"].to_numpy()})
    return (
        d.groupby(["year", "doy"])["w"].sum().unstack("doy")
        .reindex(index=list(years), columns=range(1, 366), fill_value=0.0)
        .cumsum(axis=1)
    )


@st.cache_data(show_spinner="Building the timelapse…", max_entries=4)
def timelapse_grid(skey):
    sub = get_sub(*skey)

    def yearly_grid(c):
        g = pd.DataFrame({
            "year": sub["year"].to_numpy(),
            "lat": np.floor(sub["latitude"].to_numpy() / c) * c + c / 2,
            "lon": np.floor(sub["longitude"].to_numpy() / c) * c + c / 2,
            "w": sub["weight"].to_numpy(),
        })
        return g.groupby(["year", "lat", "lon"], as_index=False)["w"].sum()

    cell_t = 0.1
    tl = yearly_grid(cell_t)
    while len(tl) > 20000 and cell_t < 5:
        cell_t *= 2
        tl = yearly_grid(cell_t)
    return tl.sort_values("year"), cell_t


# ---- One cached pass over the selected area and period -----------------------
@st.cache_data(show_spinner="Analysing the record…", max_entries=6)
def analyze(skey, region_text):
    """Every summary number the page needs for one (file, filters, period, area)
    combination. Cached, so clicking around the interface no longer re-runs
    group-bys over millions of rows."""
    (path_str, mtime, drop_low, veg_only, viirs_mode, seasonal, min_monthly, d0, d1, aoi_wkt, calib_end_year) = skey
    sub = get_sub(*skey)
    _, info = build_dataset(path_str, mtime, drop_low, veg_only, viirs_mode, seasonal, min_monthly, calib_end_year)

    lo, hi = pd.Timestamp(d0), pd.Timestamp(d1)
    first_y, last_y = int(sub["year"].min()), int(sub["year"].max())
    years = list(range(first_y, last_y + 1))

    monthly = sub.groupby(["year", "month"])["weight"].sum()
    pivot = monthly.unstack("month").reindex(index=years, columns=range(1, 13))
    covered, full = _month_masks(pivot, lo, hi)
    pivot_cov = pivot.fillna(0).where(covered)
    pivot_full = pivot.fillna(0).where(full)
    med_by_month = pivot_full.median()

    annual_by_sensor = (
        sub.groupby(["year", "sensor"], observed=True)["weight"]
        .sum().unstack(fill_value=0).reindex(years, fill_value=0)
    )
    annual_by_sensor = annual_by_sensor.loc[:, (annual_by_sensor != 0).any()]  # drop empty sensors
    annual_total = annual_by_sensor.sum(axis=1)
    annual_raw = sub.groupby("year").size().reindex(years, fill_value=0)
    full_years = [y for y in years if full.loc[y].all()]

    latest = sub["acq_date"].max()
    ly, lm, last_day = int(latest.year), int(latest.month), int(latest.day)
    current = float(sub.loc[(sub["year"] == ly) & (sub["month"] == lm), "weight"].sum())
    past_years = [y for y in years if y < ly]
    hist = (
        sub[(sub["month"] == lm) & (sub["year"] < ly) & (sub["acq_date"].dt.day <= last_day)]
        .groupby("year")["weight"]
        .sum()
        .reindex(past_years, fill_value=0)
    )
    status = status_for(current, hist) if len(hist) > 0 else None

    arch = archive_year_stats(path_str, mtime, aoi_wkt, drop_low, veg_only, viirs_mode, seasonal, min_monthly, calib_end_year)
    if arch is None:
        verdicts, year_baseline, arch_cov, arch_full = [], None, None, None
    else:
        verdicts, year_baseline, arch_cov, arch_full = arch
    alert_days = archive_alert_days(path_str, mtime, aoi_wkt, drop_low, veg_only, viirs_mode, seasonal, min_monthly, calib_end_year)

    has_frp = bool(info["flags"].get("has_frp"))
    field_notes = derive_field_notes(sub, med_by_month, info, verdicts, region_text, veg_only)

    # Honesty check: a trend fitted only on VIIRS-era years does not depend on
    # the MODIS->VIIRS scaling factor. The split year itself still contains
    # scaled MODIS months, so start strictly after it.
    first_clean = (
        info["split"].year + (1 if info["split"].month > 1 else 0)
        if info["split"] is not None else None
    )
    viirs_years = [y for y in full_years if first_clean is not None and y >= first_clean]
    trend_viirs = rel_trend(annual_total, viirs_years)
    dmax_dt = sub["acq_date"].max()
    nrt_recent = bool((pd.Timestamp.today().normalize() - dmax_dt) < pd.Timedelta(120, unit="D"))

    monthly_agg = (
        sub.groupby(["year", "month"])
        .agg(detections_viirs_equiv=("weight", "sum"), raw_detections=("weight", "size"),
             frp_mw=("frp_w", "sum"))
        .reset_index()
    )

    return dict(
        years=years, first_y=first_y, last_y=last_y,
        pivot_cov=pivot_cov, pivot_full=pivot_full, med_by_month=med_by_month, full=full,
        annual_by_sensor=annual_by_sensor, annual_total=annual_total, annual_raw=annual_raw,
        full_years=full_years,
        trend_h=rel_trend(annual_total, full_years), trend_raw=rel_trend(annual_raw, full_years),
        trend_viirs=trend_viirs, viirs_years=viirs_years, nrt_recent=nrt_recent,
        latest=latest, ly=ly, lm=lm, last_day=last_day, current=current, hist=hist, status=status,
        verdicts=verdicts, year_baseline=year_baseline, arch_cov=arch_cov, arch_full=arch_full,
        alert_days=alert_days, has_frp=has_frp, field_notes=field_notes, monthly_agg=monthly_agg,
        n_rows=int(len(sub)), w_sum=float(sub["weight"].sum()),
        frp_sum=float(sub["frp_w"].sum()), frp_max=float(sub["frp_w"].max()),
        sensors_present=[str(s) for s in sub["sensor"].unique()],
        years_present=sorted(int(y) for y in sub["year"].unique()),
        lat_c=float(sub["latitude"].mean()), lon_c=float(sub["longitude"].mean()),
    )


PAGE_CSS = """
<style>
/* Use locally available system fonts: avoids external font requests and render-blocking CSS. */
:root {
  --bg: #121212;
  --sidebar: #1a1a1a;
  --primary: #e0e0e0;
  --secondary: #b8b8b8;
  --accent: #e0e0e0;
  --surface: #1e1e1e;
  --surface-2: #262626;
  --ink: #e0e0e0;
  --ink-soft: #b8b8b8;
  --muted: #8f8f8f;
  --line: rgba(224, 224, 224, 0.14);
  --line-strong: rgba(224, 224, 224, 0.30);
  --sage: #8fb369;
  --ember: #f06428;
  --amber: #e0a938;
  --slate: #6892b5;
  --violet: #8976bd;
}

html, body, .stApp {
  background-color: var(--bg);
  color: var(--ink);
}

.stApp, .stApp p, .stApp label, .stApp li, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea, .stApp [data-baseweb="tab"] {
  font-family: __UI__;
}

[data-testid="stHeader"] {
  background: transparent;
}

.block-container {
  padding-top: 1.85rem;
  padding-bottom: 3rem;
  max-width: 1500px;
}

footer, #MainMenu, [data-testid="stAppDeployButton"] {
  visibility: hidden;
}

/* Cartographic masthead with subtle orbital graticule lines */
.masthead {
  position: relative;
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  flex-wrap: wrap;
  gap: 1rem 2rem;
  border-bottom: 1px solid var(--line-strong);
  padding: .35rem 0 1.15rem 0;
  margin-bottom: 1.25rem;
  background-image:
    linear-gradient(to right, rgba(224, 224, 224, 0.03) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(224, 224, 224, 0.03) 1px, transparent 1px);
  background-size: 36px 36px;
}
.masthead h1 {
  font-family: __DISPLAY__;
  font-size: 2.38rem;
  font-weight: 600;
  letter-spacing: -0.025em;
  line-height: 1.05;
  color: var(--ink);
  margin: 0;
  padding: 0;
}
.masthead .sub {
  color: var(--ink-soft);
  font-size: .95rem;
  line-height: 1.52;
  max-width: 62ch;
  margin: .42rem 0 0 0;
}
.telemetry {
  display: flex;
  flex-wrap: wrap;
  gap: .55rem 1.25rem;
  font-family: __MONO__;
  font-size: .78rem;
  color: var(--muted);
  padding: .5rem .8rem;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 6px;
}
.telemetry b {
  color: var(--ink);
  font-weight: 500;
}
.telemetry .stale b {
  color: var(--amber);
}

/* Sidebar */
[data-testid="stSidebar"] {
  background-color: var(--sidebar);
  border-right: 1px solid var(--line);
}
.sb-label {
  font-family: __MONO__;
  font-size: .78rem;
  font-weight: 600;
  letter-spacing: .07em;
  text-transform: uppercase;
  color: var(--muted);
  border-top: 1px solid var(--line);
  padding-top: .8rem;
  margin: 1rem 0 .4rem 0;
}
.sb-label.top {
  border-top: none;
  padding-top: 0;
  margin-top: .1rem;
}
.aoi-box {
  font-family: __MONO__;
  font-size: .78rem;
  line-height: 1.5;
  color: var(--ink-soft);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: .45rem .7rem;
  margin-top: .5rem;
}

/* Metrics */
[data-testid="stMetric"] {
  background: transparent;
  border: none;
  border-top: 1px solid var(--line);
  border-radius: 0;
  padding: .52rem 0 .32rem 0;
  margin-bottom: .25rem;
}
[data-testid="stMetricLabel"] p {
  font-size: .78rem;
  color: var(--muted);
  white-space: normal;
  line-height: 1.3;
}
[data-testid="stMetricDelta"] {
  font-family: __MONO__;
  font-size: .78rem;
}
[data-testid="stMetricValue"] {
  font-family: __MONO__;
  font-size: 1.32rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 1.65rem;
  border-bottom: 1px solid var(--line);
  margin-bottom: .75rem;
}
.stTabs [data-baseweb="tab"] {
  padding: .55rem 0;
  background: transparent;
  color: var(--muted);
  font-size: .91rem;
  font-weight: 500;
}
.stTabs [aria-selected="true"] {
  color: var(--ink) !important;
  font-weight: 600;
}
.stTabs [data-baseweb="tab-highlight"] {
  background-color: var(--accent);
  height: 2px;
}

/* Secondary accent on pills and sliders */
[data-testid="stPills"] button[aria-pressed="true"],
[data-baseweb="pill"][aria-pressed="true"],
.stPills [aria-pressed="true"] {
  background: var(--secondary) !important;
  color: #121212 !important;
  border-color: var(--secondary) !important;
}
[data-baseweb="slider"] [role="slider"],
.stSlider [role="slider"] {
  background: var(--secondary) !important;
  border-color: var(--secondary) !important;
}
[data-baseweb="slider"] [data-baseweb="slider-track-fill"],
.stSlider [class*="trackFill"],
.stSlider [class*="SliderTrack"] > div {
  background: var(--secondary) !important;
}

/* Verdict statement */
.verdict {
  border-left: 1px solid var(--line-strong);
  padding: .15rem 0 .2rem .95rem;
  margin: .35rem 0 1rem 0;
  animation: fadeSlide .35s ease-out;
}
@keyframes fadeSlide {
  from {opacity: 0; transform: translateY(5px);}
  to {opacity: 1; transform: none;}
}
@media (prefers-reduced-motion: reduce) {
  .verdict {animation: none;}
}
.verdict-meta {
  font-family: __MONO__;
  font-size: .78rem;
  color: var(--muted);
  margin-bottom: .25rem;
}
.verdict-head {
  font-family: __DISPLAY__;
  font-size: 1.58rem;
  font-weight: 600;
  letter-spacing: -0.015em;
  line-height: 1.18;
  color: var(--ink);
}
.verdict-body {
  color: var(--ink-soft);
  font-size: .91rem;
  line-height: 1.56;
  margin-top: .38rem;
}
.verdict.low, .verdict.normal, .verdict.typical {border-left-color: #6892b5;}
.verdict.low .verdict-meta, .verdict.normal .verdict-meta, .verdict.typical .verdict-meta {color: #8cb4d4;}
.verdict.elevated, .verdict.more {border-left-color: #e0a938;}
.verdict.elevated .verdict-meta, .verdict.more .verdict-meta {color: #ecc063;}
.verdict.high, .verdict.much_more {border-left-color: #f06428;}
.verdict.high .verdict-meta, .verdict.much_more .verdict-meta {color: #f48656;}
.verdict.less {border-left-color: #8976bd;}
.verdict.less .verdict-meta {color: #a695d4;}
.verdict.much_less {border-left-color: #6b57a6;}
.verdict.much_less .verdict-meta {color: #9683cc;}
.verdict.partial {border-left-color: #585c55;}

/* Field Notes cards */
.notes-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 1.5rem;
  margin: .45rem 0 1.15rem 0;
}
.fnote {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: .68rem .85rem .72rem;
  transition: background-color .14s;
}

.fnote.regime {border-left-color: var(--ember);}
.fnote.clock {border-left-color: var(--amber);}
.fnote.record {border-left-color: var(--slate);}
.fnote.orbital {border-left-color: var(--sage);}
.fnote-tag {
  font-family: __MONO__;
  font-size: .78rem;
  font-weight: 600;
  letter-spacing: .05em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: .22rem;
}
.fnote.regime .fnote-tag {color: #f48656;}
.fnote.clock .fnote-tag {color: #ecc063;}
.fnote.record .fnote-tag {color: #8cb4d4;}
.fnote.orbital .fnote-tag {color: #8f8f8f;}
.fnote-head {
  font-size: .92rem;
  font-weight: 600;
  color: var(--ink);
  line-height: 1.32;
}
.fnote-body {
  font-size: .83rem;
  line-height: 1.52;
  color: var(--ink-soft);
  margin-top: .28rem;
}

.lede {
  font-size: 1.03rem;
  line-height: 1.65;
  color: var(--ink-soft);
  max-width: 78ch;
  margin: .2rem 0 1.1rem 0;
}

/* Annual fire stripes */
.stripes-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: .5rem;
  margin: .1rem 0 .35rem 0;
}
.stripes-title {
  font-size: .87rem;
  font-weight: 600;
  color: var(--ink);
}
.stripes-key {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: __MONO__;
  font-size: .78rem;
  color: var(--muted);
}
.stripes-swatches {
  display: inline-flex;
  gap: 2px;
}
.stripes-swatches span {
  width: 12px;
  height: 8px;
  border-radius: 1px;
  display: inline-block;
}
.stripes {
  display: flex;
  height: 3.9rem;
  gap: 2px;
  padding: 2px;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 6px;
  margin: 0 0 .25rem 0;
}
.stripe {
  flex: 1;
  border-radius: 1px;
  transition: filter .14s, transform .14s;
}
.stripe:hover {
  filter: brightness(1.28);
  transform: scaleY(1.05);
}
.stripe.active {
  outline: 2px solid var(--ink);
  outline-offset: 1px;
  z-index: 2;
}
.stripe-axis {
  display: flex;
  justify-content: space-between;
  font-family: __MONO__;
  color: var(--muted);
  font-size: .78rem;
  margin-bottom: .35rem;
}

/* Year cards */
.yeargrid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(170px, 1fr));
  gap: 1rem;
  margin: 1.1rem 0 .5rem 0;
}
.yearcard {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  border: 1px solid var(--line);
  background: var(--surface);
  padding: .62rem .75rem .68rem;
  border-radius: 6px;
  transition: background-color .14s;
}

.yearcard.active {
  background: var(--surface-2);
  border-color: var(--line-strong);
}
.yearcard .y {
  font-family: __MONO__;
  font-size: 1.06rem;
  font-weight: 600;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}
.yearcard .h {
  font-size: .82rem;
  line-height: 1.35;
  color: var(--ink-soft);
  margin-top: .2rem;
}
.yearcard .s {
  font-family: __MONO__;
  font-size: .78rem;
  color: var(--muted);
  margin-top: .42rem;
  padding-top: .32rem;
  border-top: 1px solid var(--line);
}
.yearcard.much_more {border-top-color: #f06428;}
.yearcard.more {border-top-color: #e0a938;}
.yearcard.typical {border-top-color: #6892b5;}
.yearcard.less {border-top-color: #8976bd;}
.yearcard.much_less {border-top-color: #6b57a6;}
.yearcard.partial {border-top-color: #585c55; opacity: .74;}

/* Month strip */
.ribbon-title {
  font-size: .87rem;
  font-weight: 600;
  color: var(--ink);
  margin: .95rem 0 .4rem 0;
}
.ribbon {
  display: grid;
  grid-template-columns: repeat(6, 1fr);
  gap: 4px;
}
.ribbon-cell {
  height: 2.3rem;
  border-radius: 4px;
  padding: .22rem .4rem;
  display: flex;
  align-items: flex-end;
  font-family: __MONO__;
  font-size: .78rem;
  font-weight: 500;
  border: 1px solid rgba(255, 255, 255, 0.05);
}

/* Harmonization method notes */
.method-list {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
  gap: 1.5rem;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  padding: .9rem 0;
  margin: .2rem 0 1rem 0;
}
.method-item b {
  font-size: .92rem;
  color: var(--ink);
}
.method-item p {
  color: var(--ink-soft);
  font-size: .86rem;
  line-height: 1.52;
  margin: .25rem 0 0 0;
}

.region-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: .4rem;
  padding-bottom: .4rem;
  margin-bottom: .3rem;
  border-bottom: 1px solid var(--line);
}
.region-head .title {
  font-family: __DISPLAY__;
  font-size: 1.28rem;
  font-weight: 600;
  color: var(--ink);
}
.region-head .span {
  font-family: __MONO__;
  font-size: .78rem;
  color: var(--muted);
}

.landing-caption {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  flex-wrap: wrap;
  gap: .5rem 1.5rem;
  margin: .75rem 0 .5rem 0;
  color: var(--ink-soft);
  font-size: .93rem;
}

.note {
  font-size: .84rem;
  color: var(--muted);
  line-height: 1.55;
}
.credits {
  margin-top: 2.3rem;
  padding-top: .8rem;
  border-top: 1px solid var(--line);
  color: var(--muted);
  font-size: .78rem;
  line-height: 1.6;
}

[data-testid="stCustomComponentV1"] > div {
  position: relative;
  min-height: 560px;
}
[data-testid="stCustomComponentV1"] > div::after {
  content: "Loading map…";
  position: absolute;
  inset: 0;
  z-index: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #121212;
  color: #8f8f8f;
  font-size: .82rem;
  letter-spacing: .12em;
  text-transform: uppercase;
}
[data-testid="stCustomComponentV1"] iframe {
  position: relative;
  z-index: 1;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: #121212;
}
.stDownloadButton button, .stButton button {
  border-radius: 6px;
  border: 1px solid var(--line-strong);
  background-color: var(--surface);
  color: var(--ink);
  font-size: .85rem;
}
.stDownloadButton button:hover, .stButton button:hover {
  border-color: var(--accent);
  color: var(--accent);
}
</style>
"""

st.markdown(
    PAGE_CSS.replace("__UI__", FONT_UI)
    .replace("__DISPLAY__", FONT_DISPLAY)
    .replace("__MONO__", FONT_MONO),
    unsafe_allow_html=True,
)

try:
    regions, canon, geoms_wkb = load_regions()
except Exception as e:
    st.error(f"Could not load country boundaries from {NE_PATH}: {e}")
    st.stop()

stems = data_stems()


def has_data(key: str) -> bool:
    return slug(key, canon) in stems or key.replace(" ", "_") in stems


def region_label(key: str) -> str:
    return key.title() + ("  · loaded" if has_data(key) else "")


def _resolve_region_key(value) -> str | None:
    """Normalize a raw region key or formatted/translated display label back to a key in `regions`."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    if low in regions:
        return low
    base = cleaned.split("·", 1)[0].strip().lower()
    if base in regions:
        return base
    for k in regions:
        lbl = region_label(k).strip().lower()
        if low == lbl or low == _translate_text(region_label(k)).strip().lower():
            return k
    return None


# Sidebar controls
_pending_region = _resolve_region_key(st.session_state.pop("_pending_region", None))
if _pending_region is not None:
    st.session_state["region_pick"] = _pending_region
if st.session_state.pop("_clear_region", False):
    st.session_state["region_pick"] = None
if st.session_state.get("region_pick") is not None:
    st.session_state["region_pick"] = _resolve_region_key(st.session_state["region_pick"])
st.session_state.setdefault("region_pick", None)

sb = st.sidebar
sb.selectbox(
    "🌐 Language / اللغة",
    options=list(LANGUAGES.keys()),
    key="_burn_record_language",
    help="Choose the language for the interface.",
)
sb.markdown('<div class="sb-label top">Region</div>', unsafe_allow_html=True)
match = _resolve_region_key(
    sb.selectbox(
        "Region",
        sorted(regions),
        index=None,
        format_func=region_label,
        placeholder="Type any country or territory…",
        label_visibility="collapsed",
        key="region_pick",
    )
)
if match is not None:
    # _land_obj is a per-map click signature that must persist so stale
    # component values can't replay when returning to a previous map.
    st.session_state["_had_region"] = True
    if sb.button(
        "← All countries",
        key="back_to_world",
        help="Return to the world map to open a different country.",
    ):
        st.session_state["_clear_region"] = True
        st.session_state.pop("_pending_region", None)
        st.rerun()
elif st.session_state.pop("_had_region", False):
    # Returning to the world map: bump the epoch so the Folium component
    # remounts with a clean slate — st_folium's click values are sticky.
    st.session_state["_map_epoch"] = st.session_state.get("_map_epoch", 0) + 1
bbox = regions.get(match) if match else None
match_title = match.title() if match else ""
_hist = st.session_state.setdefault("_region_history", [])
if match and (not _hist or _hist[-1] != match):
    if match in _hist:
        _hist.remove(match)
    _hist.append(match)
    del _hist[:-8]

sb.markdown('<div class="sb-label">Area of interest</div>', unsafe_allow_html=True)
aoi_mode = sb.radio(
    "Area of interest",
    ["Whole region", "Draw on map", "Coordinates", "Upload file"],
    label_visibility="collapsed",
)
aoi_poly = None
aoi_upload_label = None
if match and aoi_mode == "Draw on map":
    saved = st.session_state.get("aoi_draw")
    if saved and saved["region"] == match:
        aoi_poly = shapely_wkt.loads(saved["wkt"])
    sb.caption("Use the polygon, rectangle, or circle tool at the top left of the map. To start over, press Clear drawn area.")
    sb.button("Clear drawn area", on_click=lambda: st.session_state.pop("aoi_draw", None))
elif match and aoi_mode == "Coordinates":
    kind = sb.radio("Shape", ["Bounding box", "Point and radius"], horizontal=True, label_visibility="collapsed")
    if kind == "Bounding box":
        c1, c2 = sb.columns(2)
        lat0 = c1.number_input("South latitude", -90.0, 90.0, round(bbox[0], 3), 0.1, format="%.3f", key=f"s_{match}")
        lat1 = c2.number_input("North latitude", -90.0, 90.0, round(bbox[1], 3), 0.1, format="%.3f", key=f"n_{match}")
        lon0 = c1.number_input("West longitude", -180.0, 180.0, round(bbox[2], 3), 0.1, format="%.3f", key=f"w_{match}")
        lon1 = c2.number_input("East longitude", -180.0, 180.0, round(bbox[3], 3), 0.1, format="%.3f", key=f"e_{match}")
        if lat1 > lat0 and lon1 > lon0:
            aoi_poly = box(lon0, lat0, lon1, lat1)
        else:
            sb.warning("North must be above south, and east right of west.")
    else:
        c1, c2 = sb.columns(2)
        clat = c1.number_input("Latitude", -90.0, 90.0, round((bbox[0] + bbox[1]) / 2, 3), 0.1, format="%.3f", key=f"clat_{match}")
        clon = c2.number_input("Longitude", -180.0, 180.0, round((bbox[2] + bbox[3]) / 2, 3), 0.1, format="%.3f", key=f"clon_{match}")
        rad = sb.number_input("Radius (km)", 1.0, 2000.0, 50.0, 5.0, key=f"rad_{match}")
        aoi_poly = circle_polygon(clon, clat, rad * 1000.0)
elif match and aoi_mode == "Upload file":
    _up_file = sb.file_uploader(
        "Upload AOI boundary",
        type=["geojson", "json", "kml", "gpkg", "zip"],
        key=f"aoi_upload_{match}",
        help="Upload a GeoJSON, KML, GeoPackage, or zipped Shapefile (.zip containing .shp, .shx, .dbf, .prj).",
    )
    if _up_file is not None:
        _buf_key = f"aoi_buf_km_{match}"
        _buf_km = float(st.session_state.get(_buf_key, 5.0))
        _parsed = parse_uploaded_aoi(_up_file.getvalue(), _up_file.name, _buf_km)
        if _parsed["error"]:
            sb.error(_parsed["error"])
        else:
            if _parsed["buffered"]:
                _new_buf = sb.number_input(
                    "Point/line buffer (km)",
                    min_value=0.5,
                    max_value=200.0,
                    value=_buf_km,
                    step=1.0,
                    key=_buf_key,
                    help="The uploaded file contains points or lines. A buffer radius turns them into an AOI polygon.",
                )
                if abs(float(_new_buf) - _buf_km) > 1e-6:
                    _parsed = parse_uploaded_aoi(_up_file.getvalue(), _up_file.name, float(_new_buf))
            _chosen_wkt = _parsed["union_wkt"]
            _chosen_name = Path(_up_file.name).stem
            if _parsed["n_features"] > 1 and _parsed["geoms"]:
                _feat_labels = ["All features merged"] + [lbl for lbl, _ in _parsed["geoms"]]
                _pick_feat = sb.selectbox(
                    "Feature to inspect",
                    _feat_labels,
                    key=f"aoi_feat_{match}_{_up_file.name}",
                )
                if _pick_feat != "All features merged":
                    _wkt_map = dict(_parsed["geoms"])
                    if _pick_feat in _wkt_map:
                        _chosen_wkt = _wkt_map[_pick_feat]
                        _chosen_name = _pick_feat
            aoi_poly = shapely_wkt.loads(_chosen_wkt)
            aoi_upload_label = _chosen_name
            if _parsed["assumed_crs"]:
                sb.caption("No coordinate system found in file; assumed WGS84 (EPSG:4326).")
            sb.caption(
                f"Loaded {_parsed['n_features']:,} feature{'' if _parsed['n_features'] == 1 else 's'} from `{_up_file.name}`."
            )
    else:
        sb.caption("Drop a GeoJSON, KML, GeoPackage, or zipped Shapefile to clip the archive to an exact boundary.")

sb.markdown('<div class="sb-label">Period</div>', unsafe_allow_html=True)
date_box = sb.container()
sb.markdown('<div class="sb-label">Map display</div>', unsafe_allow_html=True)
layer = sb.selectbox(
    "Map layer",
    ["Points", "Density grid", "Change vs baseline", "Day vs night (solar)"],
    label_visibility="collapsed",
)
style = sb.selectbox("Base map", list(TILES), label_visibility="collapsed")
sb.markdown('<div class="sb-label">Data cleaning</div>', unsafe_allow_html=True)
with sb.expander("Quality and harmonization"):
    drop_low = st.checkbox(
        "Drop low-confidence detections",
        True,
        help="Removes MODIS confidence below 30 and VIIRS 'low'.",
    )
    veg_only = st.checkbox(
        "Vegetation fires only",
        True,
        help="Keeps FIRMS type 0 and drops volcanoes, gas flares, and static industrial heat sources.",
    )
    viirs_mode = st.radio(
        "VIIRS satellites",
        ["SNPP only", "All, normalized per satellite"],
        help="SNPP has flown since 2012. Adding NOAA-20 and NOAA-21 increases raw overpasses without more fire.",
    )
    scaling = st.radio(
        "MODIS to VIIRS scaling",
        ["Single factor", "By calendar month"],
        help="Monthly factors track seasonal differences in small agricultural fires missed by MODIS.",
    )
    min_monthly = st.number_input(
        "Min. detections per overlap month",
        1,
        500,
        10,
        help="Months below this threshold are skipped when estimating the scaling ratio.",
    )
    calib_year = st.number_input(
        "Calibrate MODIS→VIIRS through year",
        2012,
        pd.Timestamp.today().year,
        2019,
        help="Overlap months after this year are excluded from the scaling fit. "
        "Terra/Aqua orbit drift in recent years can bias the ratio.",
    )

# ---- Load the record --------------------------------------------------------
viirs_key = "snpp" if viirs_mode.startswith("SNPP") else "all"
seasonal_on = scaling.startswith("By")
aoi_wkt = aoi_poly.wkt if aoi_poly is not None else None
region_text = match_title + (f" ({aoi_upload_label})" if aoi_upload_label else (" (selected area)" if aoi_poly is not None else ""))

sub, info, S, skey, path = None, None, None, None, None
data_ready = False
dmax = None

if match:
    path = find_data_file(match, canon)
    if path is None:
        st.info(
            f"No hotspot file found for {match_title} yet. Drop a FIRMS archive file at "
            f"`data/{slug(match, canon)}.csv` (or `.parquet`) to open its record."
        )
    else:
        mtime = path.stat().st_mtime
        try:
            hot, info = build_dataset(
                str(path), mtime, drop_low, veg_only, viirs_key, seasonal_on, int(min_monthly), int(calib_year)
            )
        except Exception as e:
            st.error(f"Could not process {path.name}: {e}")
            st.stop()

        if hot.empty:
            st.warning("No detections left after the current quality filters.")
        else:
            data_ready = True
            dmin, dmax = info["dmin"], info["dmax"]
            with date_box:
                if dmin < dmax:
                    d0, d1 = st.slider(
                        "Date range",
                        dmin,
                        dmax,
                        (dmin, dmax),
                        format="YYYY-MM-DD",
                        label_visibility="collapsed",
                    )
                else:
                    d0, d1 = dmin, dmax
            skey = (str(path), mtime, drop_low, veg_only, viirs_key, seasonal_on,
                    int(min_monthly), str(d0), str(d1), aoi_wkt, int(calib_year))
            sub = get_sub(*skey)
            if sub.empty:
                st.warning(
                    "No hotspots in this area and period." if aoi_poly is not None else "No hotspots in this date range."
                )
                sub = None

aoi_area = _area_km2_from_wkt(aoi_poly.wkt) if aoi_poly is not None else None
if aoi_poly is not None:
    minx, miny, maxx, maxy = aoi_poly.bounds
    _aoi_hdr = f"<b>{escape(aoi_upload_label)}</b><br>" if aoi_upload_label else ""
    sb.markdown(
        f'<div class="aoi-box">{_aoi_hdr}AOI ~{aoi_area:,.0f} km²<br>'
        f"{miny:.2f}° to {maxy:.2f}° N<br>{minx:.2f}° to {maxx:.2f}° E</div>",
        unsafe_allow_html=True,
    )
report_box = sb.container()

# ---- Summary numbers (cached; the page only unpacks them) --------------------
status = None
field_notes = []
alert_days = None
has_frp = False
verdicts, vmap, year_baseline = [], {}, None
if sub is not None:
    S = analyze(skey, region_text)
    years, first_y, last_y = S["years"], S["first_y"], S["last_y"]
    pivot_cov, pivot_full, med_by_month, full = S["pivot_cov"], S["pivot_full"], S["med_by_month"], S["full"]
    annual_by_sensor, annual_total, annual_raw = S["annual_by_sensor"], S["annual_total"], S["annual_raw"]
    full_years, trend_h, trend_raw = S["full_years"], S["trend_h"], S["trend_raw"]
    trend_viirs, viirs_years, nrt_recent = S["trend_viirs"], S["viirs_years"], S["nrt_recent"]
    latest, ly, lm, last_day = S["latest"], S["ly"], S["lm"], S["last_day"]
    current, hist, status = S["current"], S["hist"], S["status"]
    verdicts, year_baseline = S["verdicts"], S["year_baseline"]
    arch_cov, arch_full = S["arch_cov"], S["arch_full"]
    vmap = {v["year"]: v for v in verdicts}
    alert_days, has_frp, field_notes = S["alert_days"], S["has_frp"], S["field_notes"]

# ---- Masthead with live telemetry -------------------------------------------
telemetry_html = ""
if sub is not None:
    sensor_str = " + ".join(s for s in ("MODIS", "VIIRS") if s in S["sensors_present"]) or "FIRMS"
    scope_str = f"AOI {aoi_area:,.0f} km²" if aoi_poly is not None else "Whole region"
    lat_c, lon_c = S["lat_c"], S["lon_c"]
    coord_str = f"{abs(lat_c):.1f}°{'N' if lat_c >= 0 else 'S'} {abs(lon_c):.1f}°{'E' if lon_c >= 0 else 'W'}"
    age_days = (date.today() - dmax).days
    if age_days <= 0:
        age_txt = "today"
    elif age_days == 1:
        age_txt = "1 day ago"
    else:
        age_txt = f"{age_days} days ago"
    stale_cls = ' class="stale"' if age_days > 30 else ""
    stale_tip = ' title="The newest detection in this file is over 30 days old. Download a fresh FIRMS extract."' if age_days > 30 else ""
    telemetry_html = (
        f'<div class="telemetry">'
        f"<span>REGION <b>{escape(match_title)}</b></span>"
        f"<span>CENTROID <b>{coord_str}</b></span>"
        f"<span>SCOPE <b>{escape(scope_str)}</b></span>"
        f"<span>RECORD <b>{escape(sensor_str)}</b></span>"
        f"<span{stale_cls}{stale_tip}>LATEST <b>{dmax:%d %b %Y}</b> ({age_txt})</span>"
        f"</div>"
    )
elif stems:
    telemetry_html = (
        f'<div class="telemetry">'
        f"<span>COUNTRIES MAPPED <b>{len(regions)}</b></span>"
        f"<span>ARCHIVES LOADED <b>{len(stems)}</b></span>"
        f"</div>"
    )

_span_txt = "Decades of satellite fire detections"
if sub is not None:
    _sy = last_y - first_y + 1
    _span_txt = f"{_sy} year{'' if _sy == 1 else 's'} of satellite fire detections"
st.markdown(
    f'<div class="masthead">'
    f"<div><h1>The Burn Record</h1>"
    f'<p class="sub">{_span_txt} calibrated across MODIS and VIIRS, '
    f"so any month, country, or custom polygon can be read against its historical baseline.</p></div>"
    f"</div>",
    unsafe_allow_html=True,
)

_SELECTED_LANGUAGE = LANGUAGES[st.session_state.get("_burn_record_language", "English")]
if _SELECTED_LANGUAGE != "en":
    _warmup_language_cache(_SELECTED_LANGUAGE)
    _probe, _probe_error = _translate_cached(
        "Choose a country on the map, or jump straight in.", _SELECTED_LANGUAGE
    )
    if _probe_error:
        _record_translation_error(_probe_error)
    elif _probe and _probe != "Choose a country on the map, or jump straight in.":
        st.session_state.pop("_burn_translation_error", None)
if _SELECTED_LANGUAGE in _RTL_LANGUAGES:
    # Injected through the un-wrapped st.markdown so the CSS itself is never sent to the translator.
    getattr(st.markdown, "__wrapped__", st.markdown)(_RTL_CSS, unsafe_allow_html=True)
if telemetry_html:
    st.markdown(telemetry_html, unsafe_allow_html=True)

draw_mode = bool(match) and aoi_mode == "Draw on map"
aoi_key = hashlib.md5(aoi_poly.wkt.encode()).hexdigest()[:8] if aoi_poly is not None else "none"

HERO_LINES = {
    "low": "Quieter than usual for this time of year.",
    "normal": "About normal for this time of year.",
    "elevated": "Busier than usual for this time of year.",
    "high": "Unusually busy for this time of year.",
}


@st.cache_resource(show_spinner=False, max_entries=2)
def country_overlay_features(loaded_keys):
    """Clickable country overlay for every loaded archive, simplified once and shared
    across sessions (it used to be rebuilt for each new browser session)."""
    feats = []
    for k in loaded_keys:
        g = shapely.from_wkb(geoms_wkb[k]).simplify(0.02, preserve_topology=True)
        feats.append({
            "type": "Feature",
            "properties": {"region": k.title(), "key": k, "status": "Ready ● · click to open"},
            "geometry": mapping(g),
        })
    return feats


@st.cache_resource(show_spinner=False, max_entries=64)
def country_boundary(key, tol=0.005):
    """Simplified outline of one country, computed once instead of on every rerun."""
    return shapely.from_wkb(geoms_wkb[key]).simplify(tol, preserve_topology=True)


@st.cache_resource(show_spinner=False, max_entries=300)
def region_geom(key):
    """Parsed full-resolution polygon, used to resolve map clicks."""
    return shapely.from_wkb(geoms_wkb[key])


def render_map(msub, tag="all", height=640):
    m = base_map(style)
    visible_fire_points = None

    # Clickable country overlay (loaded archives) — mounted under the detection
    # layers on every map so another country can be opened with one click,
    # even after zooming into a region.
    loaded_keys = tuple(k for k in regions if has_data(k) and k in geoms_wkb and k not in ALIASES)
    if loaded_keys:
        feats = country_overlay_features(loaded_keys)
        folium.GeoJson(
            {"type": "FeatureCollection", "features": feats},
            style_function=lambda f: {
                "fillColor": "#f06428",
                "fillOpacity": 0.16 if match is not None else 0.28,
                "color": "#f06428",
                "weight": 1.2 if match is not None else 1.6,
            },
            highlight_function=lambda f: {
                "fillColor": "#f06428",
                "fillOpacity": 0.45,
                "color": "#e0e0e0",
                "weight": 2.2,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["region", "status"],
                aliases=["Country", "Status"],
                sticky=True,
            ),
        ).add_to(m)

    if msub is not None:
        if layer == "Points":
            n_all, n_shown, visible_fire_points = add_points(m, msub, color_by="sensor", cache_key=(skey, tag))
            if n_shown < n_all:
                st.caption(
                    f"Showing {n_shown:,} of {n_all:,} detections from the harmonized record "
                    "(post-2012 MODIS rows are spliced out), sampled evenly per sensor. "
                    "Switch to Density grid to see full counts."
                )
        elif layer == "Day vs night (solar)":
            n_all, n_shown, visible_fire_points = add_points(m, msub, color_by="solar", cache_key=(skey, tag))
            if n_all == 0:
                st.info("This archive does not contain acquisition timestamps (`acq_time`) for day/night splitting.")
            elif n_shown < n_all:
                st.caption(
                    f"Showing {n_shown:,} of {n_all:,} timestamped detections split by local solar clock."
                )
        elif layer == "Density grid":
            cell, maxc = add_density(m, msub, (skey, tag))
            st.caption(
                f"Grid cell about {cell:g}° (~{int(cell * 111)} km). "
                f"Densest cell: {maxc:,} VIIRS-equivalent detections."
            )
        else:
            if len(full_years) >= 8:
                recent, base = full_years[-5:], full_years[:-5]
                cell, lim = add_change(m, sub, recent, base, (skey, tuple(recent), tuple(base)))
                st.caption(
                    f"Mean annual detections per cell, {recent[0]}–{recent[-1]} compared with "
                    f"{base[0]}–{base[-1]}. Orange means more fire than baseline, purple means less "
                    f"(strongest change about {lim:,.1f} per year per cell). Ignores map year/month filters."
                )
            else:
                st.info("The change layer needs at least eight complete years in the selected range.")

    # Country boundary hairline for geographic framing
    if match and aoi_poly is None and match in geoms_wkb:
        country_geom = country_boundary(match)
        folium.GeoJson(
            mapping(country_geom),
            style_function=lambda f: {
                "color": "#b8b8b8",
                "weight": 1.2,
                "opacity": 0.42,
                "fillOpacity": 0.0,
            },
        ).add_to(m)

    if aoi_poly is not None:
        folium.GeoJson(
            mapping(aoi_poly),
            style_function=lambda f: {
                "color": AOI_COLOR,
                "weight": 2,
                "dashArray": "6 4",
                "fillColor": AOI_COLOR,
                "fillOpacity": 0.05,
            },
        ).add_to(m)

    if draw_mode and data_ready:
        Draw(
            export=False,
            draw_options={"polyline": False, "marker": False, "circlemarker": False},
            edit_options={"edit": False, "remove": False},
        ).add_to(m)

    if aoi_poly is not None:
        minx, miny, maxx, maxy = aoi_poly.bounds
        _set_view(m, miny, minx, maxy, maxx, 780, height)
    elif bbox:
        _set_view(m, bbox[0], bbox[2], bbox[1], bbox[3], 780, height)
    m.get_root().html.add_child(folium.Element(ATTRIBUTION_FIX))

    ret_objs = []
    if draw_mode and data_ready:
        ret_objs = ["all_drawings", "last_object_clicked", "last_object_clicked_tooltip",
                    "last_object_clicked_popup", "last_object_clicked_count", "zoom"]
    else:
        # last_object_clicked is the click's fresh lat/lng (last_clicked goes
        # stale because feature clicks do not always fire the map handler).
        ret_objs = ["last_object_clicked", "last_object_clicked_tooltip",
                    "last_object_clicked_popup", "last_object_clicked_count", "zoom"]

    map_key = f"map-{match}-{layer}-{style}-{aoi_key}-{tag}-{st.session_state.get('_map_epoch', 0)}"
    if visible_fire_points is not None and len(visible_fire_points):
        st.caption("Click a displayed fire point to open its map popup and the detailed information panel below the map.")
    result = st_folium(
        m,
        height=height,
        use_container_width=True,
        returned_objects=ret_objs,
        key=map_key,
    )

    if result:
        tip = str(result.get("last_object_clicked_tooltip") or "")
        popup_text = str(result.get("last_object_clicked_popup") or "")
        loc = result.get("last_object_clicked")
        cnt = result.get("last_object_clicked_count")
        zoom = result.get("zoom")

        if loc and visible_fire_points is not None and len(visible_fire_points):
            try:
                click_lat = float(loc["lat"])
                click_lon = float(loc["lng"])
            except (KeyError, TypeError, ValueError):
                click_lat = click_lon = np.nan

            if np.isfinite(click_lat) and np.isfinite(click_lon):
                click_sig = (
                    map_key, cnt, round(click_lat, 6), round(click_lon, 6),
                    tip, popup_text,
                )
                if click_sig != st.session_state.get("_fire_point_click"):
                    row_pos = None
                    point_match = re.search(r"FIRE_POINT_ID\s*:\s*(\d+)", tip)
                    if point_match:
                        candidate = int(point_match.group(1))
                        if 0 <= candidate < len(visible_fire_points):
                            row_pos = candidate

                    # Fallback for older streamlit-folium builds that do not return
                    # the custom tooltip text. Only use a proximity hit when there is
                    # no conflicting non-fire feature tooltip.
                    if row_pos is None and (not tip.strip() or "fire detection" in tip.lower()):
                        coords = visible_fire_points[["latitude", "longitude"]].to_numpy(dtype=float, copy=False)
                        delta_lat = coords[:, 0] - click_lat
                        raw_delta_lon = coords[:, 1] - click_lon
                        delta_lon = ((raw_delta_lon + 180.0) % 360.0 - 180.0) * np.cos(np.radians(click_lat))
                        dist2 = delta_lat * delta_lat + delta_lon * delta_lon
                        nearest = int(np.argmin(dist2))
                        try:
                            z = float(zoom) if zoom is not None else 5.0
                        except (TypeError, ValueError):
                            z = 5.0
                        # A 7-pixel hit radius follows Leaflet's marker size at the
                        # current zoom. This avoids the old fixed 0.003-degree miss.
                        tolerance = max(0.00002, (7.0 * 360.0 / (256.0 * (2.0 ** z))) *
                                        max(np.cos(np.radians(click_lat)), 0.05))
                        if float(dist2[nearest]) <= tolerance ** 2:
                            row_pos = nearest

                    if row_pos is not None:
                        row = visible_fire_points.iloc[row_pos]
                        frp_value = float(row["frp"]) if "frp" in row.index and pd.notna(row["frp"]) else np.nan
                        type_value = float(row["firms_type"]) if "firms_type" in row.index and pd.notna(row["firms_type"]) else np.nan
                        local_hour = int(row["local_hour"]) if "local_hour" in row.index and pd.notna(row["local_hour"]) else -1
                        st.session_state["_fire_point_click"] = click_sig
                        st.session_state["_selected_fire_point"] = {
                            "map_key": map_key,
                            "date": pd.Timestamp(row["acq_date"]).strftime("%d %b %Y"),
                            "sensor": str(row["sensor"]),
                            "platform": str(row["platform"]),
                            "latitude": float(row["latitude"]),
                            "longitude": float(row["longitude"]),
                            "weight": float(row["weight"]),
                            "frp": frp_value,
                            "firms_type": type_value,
                            "local_hour": local_hour,
                        }

        # Country picks come only from clicks on the highlighted country layer.
        # Fire points, density cells and AOI borders are ignored here.
        if not (draw_mode and data_ready) and loc and cnt is not None and "click to open" in tip.lower():
            sig = (map_key, cnt)
            if sig != st.session_state.get("_land_obj"):
                st.session_state["_land_obj"] = sig
                pt = Point(float(loc["lng"]), float(loc["lat"]))
                hits = []
                for k in [k for k in regions if k in geoms_wkb and k not in ALIASES]:
                    g = region_geom(k)
                    if g.covers(pt):
                        hits.append((g.area, k))
                if hits:
                    # Prefer countries with a loaded archive; break ties by
                    # smallest polygon for overlapping boundaries.
                    with_data = [h for h in hits if has_data(h[1])]
                    pool = with_data or hits
                    picked = min(pool)[1]
                    # Re-clicking the country already open would just remount
                    # the map — skip the rerun entirely.
                    if picked != match:
                        st.session_state["_pending_region"] = picked
                        st.rerun()

    selected_fire = st.session_state.get("_selected_fire_point")
    if selected_fire and selected_fire.get("map_key") == map_key:
        with st.container(border=True):
            st.markdown("**Selected satellite fire detection**")
            frp_value = selected_fire.get("frp", np.nan)
            frp_text = f"{frp_value:,.1f} MW" if np.isfinite(frp_value) and frp_value > 0 else "Not supplied"
            f1, f2, f3, f4 = st.columns(4)
            f1.metric("Acquisition date", selected_fire["date"])
            f2.metric("Sensor", selected_fire["sensor"])
            f3.metric("Satellite", selected_fire["platform"])
            f4.metric("Reported FRP", frp_text)

            d1, d2, d3 = st.columns(3)
            d1.metric("Latitude", f"{selected_fire['latitude']:.4f}°")
            d2.metric("Longitude", f"{selected_fire['longitude']:.4f}°")
            d3.metric("VIIRS-equivalent weight", f"{selected_fire['weight']:.3f}")

            hour = selected_fire.get("local_hour", -1)
            if hour >= 0:
                st.caption(f"Estimated local solar time: about {hour:02d}:00. This is calculated from UTC acquisition time and longitude, not an exact clock time.")
            type_code = selected_fire.get("firms_type", np.nan)
            if np.isfinite(type_code):
                type_note = "vegetation fire" if int(type_code) == 0 else "non-zero FIRMS source class"
                st.caption(f"FIRMS type code: {int(type_code)} ({type_note}).")
            st.caption("A hotspot is a satellite thermal detection, not necessarily a separate fire or a measurement of burned area. The VIIRS-equivalent weight is a harmonized analysis weight, not a literal fire count.")
            clear_key = "clear_fire_pick_" + hashlib.md5(map_key.encode()).hexdigest()[:8]
            if st.button("Clear selected point", key=clear_key):
                st.session_state.pop("_selected_fire_point", None)
                # Keep the last-click signature so Streamlit does not replay the
                # component's sticky click result and immediately reselect the point.
                st.rerun()

    if draw_mode and data_ready and result and result.get("all_drawings"):
        poly = drawing_to_polygon(result["all_drawings"][-1])
        if poly is not None:
            saved = st.session_state.get("aoi_draw")
            if not saved or saved["region"] != match or saved["wkt"] != poly.wkt:
                st.session_state["aoi_draw"] = {"region": match, "wkt": poly.wkt}
                st.rerun()


def render_field_notes(notes):
    if not notes:
        return
    cards = []
    for n in notes:
        cards.append(
            f'<div class="fnote {n["key"]}">'
            f'<div class="fnote-tag">{escape(n["tag"])}</div>'
            f'<div class="fnote-head">{escape(n["head"])}</div>'
            f'<div class="fnote-body">{escape(n["body"])}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="notes-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


_CMP_COLS = ["latitude", "longitude", "acq_date", "sensor"]


def _load_compare_frame(path: Path):
    """Only the four columns the comparison needs, straight from the parquet cache
    that read_file already writes (no CSV re-parse, no extra copy kept in RAM)."""
    pq_path, _ = _cache_paths(path)
    if pq_path.exists():
        try:
            return pd.read_parquet(pq_path, columns=_CMP_COLS)
        except Exception:
            pass
    df, _ = read_file(str(path), path.stat().st_mtime)
    return df[_CMP_COLS]


@st.cache_data(show_spinner=False, max_entries=16)
def _country_compare_data(key, path_str, mtime):
    """Headline stats, monthly/annual counts and a small point sample for one
    country. Cached per file, so unrelated widget clicks never recompute it."""
    df = _load_compare_frame(Path(path_str))
    if df.empty:
        return None, None, None, None

    dates = df["acq_date"]
    yrs = dates.dt.year
    counts = yrs.value_counts().sort_index()
    if len(counts) >= 5:
        slope, _ = theil_sen(counts.index.to_numpy(float), counts.to_numpy(float))
        med = float(np.median(counts.to_numpy(float)))
        trend_pct = slope / med * 100 if med > 0 else None
    else:
        trend_pct = None
    monthly = dates.dt.month.value_counts().reindex(range(1, 13), fill_value=0).sort_index()
    stats = dict(
        country=key.replace("_", " ").title(),
        detections=len(df),
        years=f"{int(yrs.min())}\u2013{int(yrs.max())}",
        peak_month=calendar.month_name[int(monthly.idxmax())],
        trend=(f"{trend_pct:+.1f}%/yr" if trend_pct is not None else "n/a"),
    )

    n_pts = min(len(df), 800)
    sel = np.sort(np.random.default_rng(0).choice(len(df), n_pts, replace=False)) if len(df) > n_pts else np.arange(len(df))
    pts = pd.DataFrame({
        "lat": df["latitude"].to_numpy(float)[sel],
        "lon": df["longitude"].to_numpy(float)[sel],
        "sensor": df["sensor"].astype(str).to_numpy()[sel],
        "date": dates.iloc[sel].dt.strftime("%Y-%m-%d").to_numpy(),
    })
    return stats, monthly, counts, pts


def _country_compare(key, canon):
    path = find_data_file(key, canon)
    if path is None or key not in geoms_wkb:
        return None, None, None, None
    return _country_compare_data(key, str(path), path.stat().st_mtime)


@st.cache_data(show_spinner=False, max_entries=16)
def _simple_outline(key):
    return mapping(shapely.from_wkb(geoms_wkb[key]).simplify(0.02, preserve_topology=True))


def _compare_map(k, pts, slot):
    """Interactive map for one comparison slot, using the sidebar's base map."""
    m = base_map(style)
    folium.GeoJson(
        _simple_outline(k),
        style_function=lambda f: {"color": "#b8b8b8", "weight": 1.2, "opacity": 0.7, "fillOpacity": 0.0},
    ).add_to(m)
    if pts is not None and len(pts):
        feats = [
            _point_feature(float(la), float(lo), SENSOR_COLORS.get(sn, OTHER_COLOR), f"{d} \u00b7 {sn}")
            for la, lo, sn, d in zip(pts["lat"], pts["lon"], pts["sensor"], pts["date"])
        ]
        grp = folium.FeatureGroup(name="Detections")
        _add_point_layer(grp, feats, 0.65)
        grp.add_to(m)
        present = [sn for sn in ("MODIS", "VIIRS") if sn in set(pts["sensor"])]
        items = "&nbsp;&nbsp;".join(
            f'<span style="display:inline-flex;align-items:center;gap:5px;">'
            f'<span style="width:8px;height:8px;border-radius:50%;background:{SENSOR_COLORS[sn]};display:inline-block;"></span>'
            f"{sn}</span>"
            for sn in present
        )
        if items:
            m.get_root().html.add_child(folium.Element(f'<div style="{MAP_LEGEND_STYLE}">{items}</div>'))
    bb = regions.get(k)
    if bb:
        _set_view(m, bb[0], bb[2], bb[1], bb[3], 560, 420)
    m.get_root().html.add_child(folium.Element(ATTRIBUTION_FIX))
    st_folium(m, height=420, use_container_width=True, returned_objects=[],
              key=f"cmpmap-{slot}-{k}-{style}")


@st.cache_data(show_spinner="Harmonizing for the calendar\u2026", max_entries=8)
def _country_calendar(path_str, mtime, drop_low_, veg_only_, viirs_mode_, seasonal_, min_monthly_, calib_year_):
    """Harmonized (VIIRS-equivalent) detections per year x month for one country."""
    hot_c, info_c = build_dataset(path_str, mtime, drop_low_, veg_only_, viirs_mode_, seasonal_,
                                  min_monthly_, calib_year_)
    if hot_c.empty:
        return None
    piv = hot_c.groupby(["year", "month"])["weight"].sum().unstack("month").reindex(columns=range(1, 13))
    piv = piv.reindex(range(int(piv.index.min()), int(piv.index.max()) + 1)).fillna(0.0)
    d0_, d1_ = pd.Timestamp(info_c["dmin"]), pd.Timestamp(info_c["dmax"])
    first_m, last_m = pd.Timestamp(d0_.year, d0_.month, 1), pd.Timestamp(d1_.year, d1_.month, 1)
    for y in piv.index:
        for mo in piv.columns:
            ts = pd.Timestamp(int(y), int(mo), 1)
            if ts < first_m or ts > last_m:
                piv.loc[y, mo] = np.nan
    return piv


def _cmp_heatmap(piv, title, ramp, zmax, key):
    z = piv.copy()
    z.columns = [calendar.month_abbr[m] for m in range(1, 13)]
    fig = px.imshow(z, color_continuous_scale=ramp, zmin=0, zmax=zmax, aspect="auto",
                    labels=dict(x="Month", y="Year", color="Detections"))
    fig.update_yaxes(type="category", automargin=True, tickfont=dict(color="#8f8f8f"))
    fig.update_xaxes(automargin=True, tickfont=dict(color="#8f8f8f"))
    fig.update_layout(coloraxis_colorbar=dict(title=None, thickness=10, tickfont=dict(color="#8f8f8f")))
    show(tidy(fig, title, max(300, 22 * len(z) + 110)), key)


def render_compare_calendars(a, b):
    st.markdown('<div class="sb-label">Burning calendars</div>', unsafe_allow_html=True)
    pivs = {}
    for k in (a, b):
        path = find_data_file(k, canon)
        if path is None:
            continue
        pivs[k] = _country_calendar(str(path), path.stat().st_mtime, drop_low, veg_only, viirs_key,
                                    seasonal_on, int(min_monthly), int(calib_year))
    if len(pivs) < 2 or any(v is None for v in pivs.values()):
        st.info("Calendars need harmonized data for both countries.")
        return
    c1, c2 = st.columns([1, 2])
    ramp_c = c1.selectbox("Colour ramp", ["Inferno", "Viridis", "Cividis"], key="cmp_ramp",
                          help="Perceptually uniform ramps readable with colour-vision deficiency.")
    shared = c2.checkbox("Same colour scale for both countries", True, key="cmp_shared",
                         help="On: colours mean the same number of detections in both calendars, so the "
                              "busier country stands out. Off: each calendar uses its own range.")

    def top98(p):
        v = p.to_numpy(float)
        v = v[np.isfinite(v) & (v > 0)]
        return float(np.percentile(v, 98)) if v.size else 1.0

    zmaxes = {k: top98(p) for k, p in pivs.items()}
    if shared:
        zshared = max(zmaxes.values())
        zmaxes = {k: zshared for k in pivs}
    cols = st.columns(2)
    for k, col in zip((a, b), cols):
        with col:
            _cmp_heatmap(pivs[k], f"Monthly detections, {k.title()}", ramp_c, max(zmaxes[k], 1.0), f"cmp-cal-{k}")
    st.caption(
        "Harmonized (VIIRS-equivalent) detections per month, using the sidebar's data-cleaning settings. "
        "Blank cells are outside the loaded record."
    )

    # Seasonal pattern: share of the usual year's burning that falls in each month
    mn = [calendar.month_abbr[m] for m in range(1, 13)]
    fig_s = go.Figure()
    for k, col in ((a, "#22D3EE"), (b, "#A78BFA")):
        p = pivs[k]
        complete = p.dropna(how="any")
        med = (complete if len(complete) >= 3 else p).median()
        tot = float(med.sum())
        if tot > 0:
            fig_s.add_trace(go.Scatter(x=mn, y=(med / tot * 100).to_numpy(float), mode="lines+markers",
                                       name=k.title(), line=dict(color=col, width=2.5)))
    fig_s.update_yaxes(title="% of the usual year", ticksuffix="%")
    show(tidy(fig_s, "Seasonal pattern: when each country usually burns", 320), f"cmp-season-{a}-{b}")
    st.caption("Median month as a share of the median year, so countries with very different totals "
               "can be compared on timing alone.")


def render_compare():
    st.markdown(
        '<p class="lede">Compare two countries side by side. The country you have open is '
        "pre-selected as <b>A</b> and the one you had open before it as <b>B</b>. Maps use "
        "the base map chosen in the sidebar.</p>",
        unsafe_allow_html=True,
    )
    opts = sorted(k for k in regions if has_data(k) and k not in ALIASES and k in geoms_wkb)
    if len(opts) < 2:
        st.info("At least two country archives are needed for comparison.")
        return

    # Re-sync the two slots whenever the open country changes
    hist = st.session_state.get("_region_history", [])
    want_a = match if match in opts else None
    want_b = next((k for k in reversed(hist) if k in opts and k != want_a), None)
    if st.session_state.get("_cmp_sync") != match:
        st.session_state["_cmp_sync"] = match
        if want_a:
            st.session_state["cmp_a"] = want_a
        if want_b:
            st.session_state["cmp_b"] = want_b
    if st.session_state.get("cmp_a") not in opts:
        st.session_state["cmp_a"] = want_a or opts[0]
    if st.session_state.get("cmp_b") not in opts:
        st.session_state["cmp_b"] = want_b or next(k for k in opts if k != st.session_state["cmp_a"])

    c1, c2 = st.columns(2)
    a = c1.selectbox("Country A", opts, key="cmp_a", format_func=lambda k: k.title() + ("  \u00b7 open now" if k == match else ""))
    b = c2.selectbox("Country B", opts, key="cmp_b", format_func=lambda k: k.title() + ("  \u00b7 open now" if k == match else ""))
    if a == b:
        st.warning("Pick two different countries.")
        return
    stats, monthly_a, annual_a, pts_a = {}, {}, {}, {}
    with st.spinner("Loading comparison\u2026"):
        for k in (a, b):
            stt, mo, an, pt = _country_compare(k, canon)
            stats[k], monthly_a[k], annual_a[k], pts_a[k] = stt, mo, an, pt
    cols = st.columns(2)
    for slot, (k, col) in enumerate(zip((a, b), cols)):
        with col:
            if stats[k]:
                _compare_map(k, pts_a[k], slot)
                st.markdown(
                    f"**{stats[k]['country']}** \u2014 {stats[k]['detections']:,} detections \u00b7 "
                    f"{stats[k]['years']} \u00b7 peak {stats[k]['peak_month']} \u00b7 trend {stats[k]['trend']}"
                )
            else:
                st.info(f"No usable detections for {k.title()}.")
    if all(stats.values()):
        st.dataframe(pd.DataFrame([stats[a], stats[b]]), hide_index=True)

    if all(monthly_a.get(k) is not None for k in (a, b)):
        mn = [calendar.month_abbr[m] for m in range(1, 13)]
        fig_m = go.Figure()
        for k, col in ((a, "#22D3EE"), (b, "#A78BFA")):
            fig_m.add_trace(go.Scatter(
                x=mn, y=monthly_a[k].to_numpy(float), mode="lines", name=stats[k]["country"],
                line=dict(color=col, width=2),
            ))
        fig_m.update_layout(
            title="Detections by calendar month", height=340, template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_PLOT, color="#b8b8b8", size=12),
            legend=dict(orientation="h", y=1.12, font=dict(color="#b8b8b8")),
            margin=dict(l=8, r=8, t=60, b=8),
        )
        fig_m.update_yaxes(gridcolor="rgba(224,224,224,0.08)", zeroline=False)
        fig_m.update_xaxes(gridcolor="rgba(224,224,224,0.05)")
        show(fig_m, f"cmp-month-{a}-{b}")

    if all(annual_a.get(k) is not None for k in (a, b)):
        yrs = sorted(set(annual_a[a].index) | set(annual_a[b].index))
        fig_y = go.Figure()
        for k, col in ((a, "#22D3EE"), (b, "#A78BFA")):
            fig_y.add_trace(go.Bar(
                x=yrs, y=[float(annual_a[k].get(y, 0)) for y in yrs],
                name=stats[k]["country"], marker_color=col, opacity=0.75,
            ))
        fig_y.update_layout(
            title="Detections per year", height=340, template="plotly_dark", barmode="group",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_PLOT, color="#b8b8b8", size=12),
            legend=dict(orientation="h", y=1.12, font=dict(color="#b8b8b8")),
            margin=dict(l=8, r=8, t=60, b=8),
        )
        fig_y.update_yaxes(gridcolor="rgba(224,224,224,0.08)", zeroline=False)
        fig_y.update_xaxes(gridcolor="rgba(224,224,224,0.05)", tickangle=-45)
        show(fig_y, f"cmp-year-{a}-{b}")

    render_compare_calendars(a, b)


def render_predict(sub, style, match, bbox, aoi_poly, region_text, skey):
    st.markdown(
        f'<p class="lede">Two tools that look at recent and unusual activity: a conservative '
        f"<b>fire-source classifier</b> that flags persistent industrial/static heat sources so "
        f"they are not mistaken for landscape fire, and a <b>recent-activity footprint</b> that "
        f"buffers the latest ignition clusters outward. Both are approximations — read the caveats.</p>",
        unsafe_allow_html=True,
    )

    # ---- Source classification ----
    st.markdown('<div class="sb-label">Fire source classification</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([2, 1, 1])
    c1.caption(
        "Classified per ~1 km cell across the whole selected period. Only cells that recur "
        "year-round on many separate days are flagged as industrial/static sources; everything "
        "else stays 'Vegetation / agricultural (unresolved)' — FIRMS cannot separate field "
        "burning from wildfire without land-cover data. FIRMS type 1–3 detections are labelled "
        "directly when the vegetation-only filter is off."
    )
    show_classes = c2.checkbox("Classify sources", True, key="src_class_on")
    if show_classes:
        summ = source_summary(skey)
        counts = summ.set_index("cls")["viirs_eq"]
        det_counts = summ.set_index("cls")["detections"]
    else:
        counts = pd.Series({"Vegetation / agricultural (unresolved)": float(sub["weight"].sum())}, dtype=float)
        det_counts = pd.Series({"Vegetation / agricultural (unresolved)": float(len(sub))}, dtype=float)

    order = [c for c in SRC_CLASSES if c in counts.index] + [
        c for c in counts.index if c not in SRC_CLASSES]
    if len(counts):
        chart_df = pd.DataFrame({
            "cls": order,
            "viirs_eq": counts.reindex(order).fillna(0).to_numpy(),
            "detections": det_counts.reindex(order).fillna(0).round(0).astype(int).to_numpy(),
        })
        fig = px.bar(
            chart_df, x="viirs_eq", y="cls", orientation="h",
            labels=dict(viirs_eq="VIIRS-equivalent detections", cls="", detections="Raw detections"),
            color="cls",
            color_discrete_map={c: SRC_COLORS.get(c, "#8f8f8f") for c in order},
            hover_data={"detections": True, "viirs_eq": ":.0f"},
        )
        fig.update_layout(height=max(220, 34 * len(order)), showlegend=False, margin=dict(l=8, r=8, t=8, b=8))
        show(tidy(fig, "", 240), "srctypes")

    # ---- Recent activity footprint ----
    st.markdown('<div class="sb-label">Recent activity footprint (heuristic)</div>', unsafe_allow_html=True)
    p1, p2, p3 = st.columns(3)
    window = p1.select_slider("Recent window (days)", options=[7, 14, 30, 60, 120], value=30,
                              key="spread_window", format_func=lambda d: f"{d} d")
    rate = p2.select_slider("Spread rate (km/day)", options=[0.5, 1, 2, 3, 5], value=2,
                            key="spread_rate", format_func=lambda r: f"{r:g} km/d")
    horizon = p3.select_slider("Project ahead (days)", options=[1, 3, 7, 14], value=7,
                               key="spread_horizon", format_func=lambda d: f"{d} d")

    cutoff = sub["acq_date"].max() - pd.Timedelta(window, unit="D")
    src = sub[sub["acq_date"] >= cutoff]
    st.caption(
        f"Using {fmt(len(src))} detections ending {sub['acq_date'].max():%d %b %Y} "
        f"(the 'recent' window is relative to the end of your selected period). Circles buffer "
        f"each active cluster by {rate * horizon:g} km at {rate:g} km/day — an upper-bound "
        f"envelope, not a prediction. No wind, terrain, fuel, or still-burning assumption."
    )
    if src.empty:
        st.info("No detections in that recent window — widen it or pick another period.")
        return

    cell = 0.1
    cl = src.assign(
        glat=(src["latitude"] / cell).round() * cell,
        glon=(src["longitude"] / cell).round() * cell,
    ).groupby(["glat", "glon"], as_index=False).agg(
        n=("weight", "size"), w=("weight", "sum"),
        la=("latitude", "mean"), lo=("longitude", "mean"),
    ).sort_values("w", ascending=False).head(30)

    m = base_map(style)
    max_w = float(cl["w"].max()) if len(cl) else 1.0
    for _, r in cl.iterrows():
        intensity = r["w"] / max_w
        col = "#f06428" if intensity > 0.66 else ("#e8a13c" if intensity > 0.33 else "#c96f2e")
        folium.Circle(
            location=[r["la"], r["lo"]],
            radius=rate * horizon * 1000,
            color=col, weight=1.5, opacity=0.85,
            fill=True, fill_color=col, fill_opacity=0.10 + 0.18 * intensity,
            popup=(f"{int(r['n']):,} detections in window<br>"
                   f"Projected reach: {rate * horizon:g} km"),
        ).add_to(m)
        folium.CircleMarker(
            location=[r["la"], r["lo"]], radius=4, color="#e0e0e0", weight=1,
            fill=True, fill_color=col, fill_opacity=0.95,
            tooltip=f"{int(r['n']):,} recent detections",
        ).add_to(m)

    legend_html = (
        f'<div style="{MAP_LEGEND_STYLE}">'
        "<b>Recent activity footprint</b><br>"
        '<span style="color:#f06428">●</span> high-activity cluster &nbsp;'
        '<span style="color:#e8a13c">●</span> medium &nbsp;'
        '<span style="color:#c96f2e">●</span> lower<br>'
        f"circles = {rate * horizon:g} km reach at {rate:g} km/day over {horizon} d"
        "</div>"
    )
    m.get_root().html.add_child(folium.Element(legend_html))

    if aoi_poly is not None:
        folium.GeoJson(
            mapping(aoi_poly),
            style_function=lambda f: {"color": AOI_COLOR, "weight": 2, "dashArray": "6 4",
                                      "fillColor": AOI_COLOR, "fillOpacity": 0.05},
        ).add_to(m)
    elif bbox:
        _set_view(m, bbox[0], bbox[2], bbox[1], bbox[3], 900, 560)
    else:
        _set_view(m, cl["la"].min() - 0.5, cl["lo"].min() - 0.5,
                  cl["la"].max() + 0.5, cl["lo"].max() + 0.5, 900, 560)
    st_folium(m, height=560, use_container_width=True, returned_objects=[],
              key=f"spread-{match}-{window}-{rate}-{horizon}-{aoi_key}")

    st.caption(
        f"Top {len(cl)} ignition clusters from {fmt(len(src))} recent detections. "
        "Treat the circles as an upper-bound envelope, not a prediction of perimeter."
    )


def forecast_monthly(sub: pd.DataFrame, horizon: int = 6):
    """Forecast the next months of harmonized VIIRS-equivalent fire detections."""
    if sub.empty:
        return None

    monthly = (
        sub.groupby(["year", "month"])["weight"]
        .sum()
        .reset_index()
    )
    monthly["date"] = pd.to_datetime(
        monthly["year"].astype(str) + "-" + monthly["month"].astype(str) + "-01"
    )
    monthly = monthly.sort_values("date").set_index("date")["weight"]

    full_idx = pd.date_range(monthly.index.min(), monthly.index.max(), freq="MS")
    y = monthly.reindex(full_idx, fill_value=0.0).astype(float)

    if len(y) < 24:
        return None

    train = y.iloc[:-3] if len(y) >= 27 else y
    test = y.iloc[len(train):] if len(y) >= 27 else y.iloc[0:0]

    seasonal = train.groupby(train.index.month).median()
    seasonal = seasonal.reindex(range(1, 13)).fillna(0.0)

    deseason = train - train.index.month.map(seasonal)
    x = np.arange(len(deseason), dtype=float)
    slope, intercept = theil_sen(x, deseason.to_numpy())

    fitted = seasonal.reindex(train.index.month).to_numpy() + slope * x + intercept
    errors = train.to_numpy() - fitted
    errors = errors[np.isfinite(errors)]

    low_q = float(np.quantile(errors, 0.10)) if len(errors) >= 8 else -1.0
    high_q = float(np.quantile(errors, 0.90)) if len(errors) >= 8 else 1.0

    rows = []
    last_date = y.index[-1]
    for step in range(1, int(horizon) + 1):
        nxt = last_date + pd.offsets.MonthBegin(step)
        seasonal_value = float(seasonal.loc[nxt.month])
        trend_value = slope * (len(train) + step - 1) + intercept
        centre = max(0.0, seasonal_value + trend_value)
        rows.append({
            "month": nxt,
            "forecast": centre,
            "low": max(0.0, centre + low_q),
            "high": max(centre, centre + high_q),
        })

    out = pd.DataFrame(rows)

    metrics = None
    if len(test):
        preds, actuals = [], []
        for actual_date in test.index:
            history = y.loc[:actual_date - pd.offsets.MonthBegin(1)]
            if len(history) < 18:
                continue
            seas = history.groupby(history.index.month).median()
            seas = seas.reindex(range(1, 13)).fillna(0.0)
            resid = history - history.index.month.map(seas)
            sl, ic = theil_sen(
                np.arange(len(resid), dtype=float), resid.to_numpy()
            )
            pred = max(
                0.0,
                float(seas.loc[actual_date.month]) + sl * len(resid) + ic,
            )
            preds.append(pred)
            actuals.append(float(y.loc[actual_date]))

        if preds:
            preds = np.asarray(preds)
            actuals = np.asarray(actuals)
            mae = float(np.mean(np.abs(preds - actuals)))
            denom = np.maximum(np.abs(actuals), 1.0)
            mape = float(np.mean(np.abs(preds - actuals) / denom) * 100)
            metrics = {"mae": mae, "mape": mape, "n": len(preds)}

    return {"forecast": out, "history": y, "metrics": metrics}


@st.cache_data(show_spinner="Building forecast\u2026", max_entries=6)
def forecast_for(skey, horizon):
    sub = get_sub(*skey)
    return forecast_monthly(sub, horizon)


def _forecast_cell_medians(sub, target_month, cell_size):
    hist = sub[sub["month"] == int(target_month)]
    if hist.empty:
        return pd.DataFrame()
    work = pd.DataFrame({
        "glat": np.floor(hist["latitude"].to_numpy() / cell_size) * cell_size + cell_size / 2,
        "glon": np.floor(hist["longitude"].to_numpy() / cell_size) * cell_size + cell_size / 2,
        "year": hist["year"].to_numpy(),
        "w": hist["weight"].to_numpy(),
    })
    yearly = work.groupby(["glat", "glon", "year"], as_index=False)["w"].sum()
    points = yearly.groupby(["glat", "glon"], as_index=False)["w"].median()
    return points.rename(columns={"w": "predicted"})


@st.cache_data(show_spinner="Building forecast map\u2026", max_entries=24)
def _forecast_cell_medians_cached(skey, target_month, cell_size):
    """The expensive part of the forecast map (a pass over every detection in that
    calendar month). It does not depend on the trend multiplier or the number of points,
    so those sliders no longer trigger it."""
    return _forecast_cell_medians(get_sub(*skey), target_month, cell_size)


def forecast_points(sub: pd.DataFrame, target_month: int, trend_multiplier: float = 1.0,
                    cell_size: float = 0.25, top_n: int = 500, skey=None):
    """Return predicted fire-activity points for one future calendar month."""
    if sub.empty:
        return pd.DataFrame()
    if skey is not None:
        points = _forecast_cell_medians_cached(skey, int(target_month), float(cell_size)).copy()
    else:
        points = _forecast_cell_medians(sub, target_month, cell_size)
    if points.empty:
        return pd.DataFrame()

    points = points[points["predicted"] > 0]
    if points.empty:
        return points

    points["predicted"] = points["predicted"] * float(max(trend_multiplier, 0.0))
    points = points.sort_values("predicted", ascending=False).head(int(top_n))
    points["lat"] = points["glat"]
    points["lon"] = points["glon"]
    return points.reset_index(drop=True)


def render_forecast(sub, match, bbox, aoi_poly, region_text, skey, style="Dark"):
    geomswkb = globals().get("geoms_wkb", {})

    st.markdown(
        f'<p class="lede">Forecast the next months of satellite-detected fire activity in '
        f'<b>{escape(region_text)}</b>. The large map below shows the whole country and the '
        f'places where fire activity is statistically expected to be highest.</p>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1, 1, 2])
    horizon = c1.select_slider(
        "Forecast horizon",
        options=[1, 2, 3, 4, 5, 6, 9, 12],
        value=6,
        key="forecast_horizon",
        format_func=lambda n: f"{n} month{'s' if n != 1 else ''}",
    )
    show_history = c2.checkbox(
        "Show history",
        value=True,
        key="forecast_show_history",
        help="Display the observed monthly record behind the forecast.",
    )

    result = forecast_for(skey, horizon)
    if result is None:
        st.info(
            "At least 24 monthly observations are needed for a stable forecast. "
            "Load a longer date range or choose a larger area."
        )
        return

    fc = result["forecast"]
    history = result["history"]
    metrics = result["metrics"]

    latest = history.index[-1]
    total_fc = float(fc["forecast"].sum())

    m1, m2, m3 = st.columns(3)
    m1.metric(
        f"Next {horizon} months",
        fmt(total_fc),
        help="Sum of forecast VIIRS-equivalent detections.",
    )
    m2.metric(
        "Average month",
        fmt(total_fc / horizon),
        help="Forecast detections per month, averaged across the forecast horizon.",
    )
    if metrics:
        m3.metric(
            "Backtest MAPE",
            f"{metrics['mape']:.0f}%",
            help=(
                "Mean absolute percentage error when the model was tested on the "
                f"final {metrics['n']} observed months. Lower is better."
            ),
        )
    else:
        m3.metric("Backtest", "Not enough history")

    fig = go.Figure()

    if show_history:
        fig.add_trace(
            go.Scatter(
                x=history.index,
                y=history.to_numpy(),
                mode="lines",
                name="Observed",
                line=dict(color=VIIRS_COLOR, width=2),
            )
        )

    forecast_x = [latest] + fc["month"].tolist()
    forecast_y = [float(history.iloc[-1])] + fc["forecast"].tolist()
    low_y = [float(history.iloc[-1])] + fc["low"].tolist()
    high_y = [float(history.iloc[-1])] + fc["high"].tolist()

    fig.add_trace(
        go.Scatter(
            x=forecast_x + forecast_x[::-1],
            y=high_y + low_y[::-1],
            fill="toself",
            fillcolor="rgba(240,100,40,0.16)",
            line=dict(width=0),
            hoverinfo="skip",
            name="80% range",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_x,
            y=forecast_y,
            mode="lines+markers",
            name="Forecast",
            line=dict(color="#f06428", width=3, dash="dash"),
            marker=dict(size=6),
        )
    )

    fig.update_yaxes(title="VIIRS-equivalent detections")
    show(
        tidy(
            fig,
            f"Monthly fire-activity forecast \u2014 next {horizon} months",
            380,
        ),
        "forecast-chart",
    )

    st.caption(
        "The shaded band is an empirical 80% range based on errors from historical "
        "one-month-ahead forecasts. This is a statistical forecast from historical FIRMS "
        "activity, not a weather-, fuel-, or ignition-driven fire-danger forecast."
    )

    st.markdown(
        '<div class="sb-label">Country forecast map \u2014 predicted fire points</div>',
        unsafe_allow_html=True,
    )

    if fc.empty:
        st.info("No forecast months are available for the map.")
        return

    map_c1, map_c2, map_c3 = st.columns([2, 1, 1])
    month_options = fc["month"].dt.strftime("%b %Y").tolist()
    chosen_label = map_c1.select_slider(
        "Forecast month",
        options=month_options,
        value=month_options[0],
        key="forecast_map_month",
    )
    chosen_row = fc.loc[fc["month"].dt.strftime("%b %Y") == chosen_label].iloc[0]
    target_month = int(chosen_row["month"].month)

    cell_size = map_c2.select_slider(
        "Prediction cluster size",
        options=[0.05, 0.1, 0.25, 0.5],
        value=0.25,
        key="forecast_cell_size",
        format_func=lambda x: f"{x:g}\u00b0",
    )
    top_n = map_c3.select_slider(
        "Predicted points",
        options=[100, 250, 500, 750, 1000],
        value=500,
        key="forecast_top_points",
    )

    hist_month_total = float(history[history.index.month == target_month].median())
    trend_multiplier = (
        float(chosen_row["forecast"]) / hist_month_total
        if hist_month_total > 0 else 1.0
    )

    points = forecast_points(
        sub,
        target_month,
        trend_multiplier=trend_multiplier,
        cell_size=float(cell_size),
        top_n=int(top_n),
        skey=skey,
    )

    if points.empty:
        st.info(
            "No historical activity was found for this calendar month in the selected "
            "area. Try a larger area, a longer date range, or another forecast month."
        )
    else:
        m = base_map(style)

        country_geom = None
        if match is not None and geomswkb and match in geomswkb:
            country_geom = shapely.from_wkb(geomswkb[match])
            folium.GeoJson(
                mapping(country_geom),
                style_function=lambda f: {
                    "color": "#e0e0e0",
                    "weight": 2.2,
                    "opacity": 0.85,
                    "fillColor": "#f06428",
                    "fillOpacity": 0.04,
                },
            ).add_to(m)

        vmax = float(points["predicted"].max())
        cmap = colormaps["YlOrRd"]

        forecast_features = []
        for r in points.itertuples(index=False):
            value = float(r.predicted)
            intensity = value / vmax if vmax > 0 else 0.0
            colour = colors.to_hex(cmap(0.25 + 0.75 * intensity))
            forecast_features.append({
                "type": "Feature",
                "properties": {
                    "color": colour,
                    "tip": (
                        f"Forecast month: {chosen_label} · "
                        f"{value:,.0f} VIIRS-equivalent detections · "
                        f"{float(r.lat):.3f}, {float(r.lon):.3f}"
                    ),
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(r.lon), float(r.lat)],
                },
            })

        folium.GeoJson(
            {"type": "FeatureCollection", "features": forecast_features},
            marker=folium.CircleMarker(
                radius=6, weight=1.2, fill=True, fill_opacity=0.78,
            ),
            style_function=lambda feature: {
                "color": feature["properties"]["color"],
                "fillColor": feature["properties"]["color"],
                "weight": 1.2,
                "fillOpacity": 0.78,
            },
            tooltip=folium.GeoJsonTooltip(fields=["tip"], aliases=["Predicted fire activity"], sticky=False),
        ).add_to(m)

        if aoi_poly is not None:
            folium.GeoJson(
                mapping(aoi_poly),
                style_function=lambda f: {
                    "color": AOI_COLOR,
                    "weight": 2,
                    "dashArray": "6 4",
                    "fillColor": AOI_COLOR,
                    "fillOpacity": 0.05,
                },
            ).add_to(m)

        if country_geom is not None:
            minx, miny, maxx, maxy = country_geom.bounds
            _set_view(m, miny, minx, maxy, maxx, 1200, 760)
        elif aoi_poly is not None:
            minx, miny, maxx, maxy = aoi_poly.bounds
            _set_view(m, miny, minx, maxy, maxx, 1200, 760)
        elif bbox:
            _set_view(m, bbox[0], bbox[2], bbox[1], bbox[3], 1200, 760)
        else:
            m.location = [
                float(points["lat"].mean()),
                float(points["lon"].mean()),
            ]
            m.options["zoom"] = 5

        m.get_root().html.add_child(
            folium.Element(
                f'<div style="{MAP_LEGEND_STYLE}">'
                f'<div style="color:#8f8f8f;font-size:10px;margin-bottom:4px;">'
                f'PREDICTED FIRE POINTS \u2014 {escape(chosen_label)}</div>'
                f'<div style="display:flex;align-items:center;gap:8px;">'
                f'<span>Lower</span>'
                f'<span style="width:110px;height:8px;border-radius:2px;'
                f'background:linear-gradient(90deg,#ffffcc,#fd8d3c,#800026);'
                f'display:inline-block;"></span>'
                f'<span>{vmax:,.0f}</span>'
                f'</div></div>'
            )
        )

        forecast_map_key = (
            f"forecast-country-points-{match}-{target_month}-{cell_size}-{top_n}-"
            f"{str(aoi_poly.wkt)[:64] if aoi_poly is not None else 'no-aoi'}"
        )
        st_folium(
            m,
            height=760,
            use_container_width=True,
            returned_objects=[],
            key=forecast_map_key,
        )

        st.caption(
            f"The map shows the whole country outline and the {len(points)} highest-expected "
            f"fire-activity points for {chosen_label}. Each point represents a "
            f"{cell_size:g}\u00b0 prediction cluster; redder points indicate higher "
            f"expected fire activity. The country-wide trend multiplier is "
            f"{trend_multiplier:.2f}\u00d7."
        )

    table = fc.copy()
    table["Month"] = table["month"].dt.strftime("%b %Y")
    table["Forecast"] = table["forecast"].round(0).astype(int)
    table["Low (80%)"] = table["low"].round(0).astype(int)
    table["High (80%)"] = table["high"].round(0).astype(int)
    st.dataframe(
        table[["Month", "Forecast", "Low (80%)", "High (80%)"]],
        hide_index=True,
        use_container_width=True,
    )

    with st.expander("How this forecast works"):
        st.markdown(
            """
- **Seasonal component:** for every calendar month, the model uses the median number of harmonized detections observed in that month.
- **Trend component:** it removes the seasonal pattern, fits a Theil\u2013Sen trend to what remains, and extends that trend forward.
- **Country map:** for the selected future month, each prediction point uses its own historical median activity for that calendar month, then applies the country-wide trend multiplier.
- **Backtest:** the final observed months are withheld, forecast using only earlier data, and compared with what actually happened.

**Important limitation:** these are predicted activity locations based on historical satellite detections. They are not confirmed future fires, ignition points, or fire perimeters. The model cannot predict a new ignition, wind direction, exact fire spread, or future weather.
            """
        )



# ---------------------------------------------------------------------------
# Help section (FAQ, video guide, contact, glossary)
# ---------------------------------------------------------------------------
# Fill these in; anything left empty is hidden or shown as "coming soon".
HELP_VIDEO_URL = ""   # paste your YouTube link, e.g. "https://www.youtube.com/watch?v=XXXXXXXXXXX"
CONTACT_EMAIL = ""    # e.g. "team@example.com"
CONTACT_LINKS = {}    # e.g. {"GitHub": "https://github.com/you/burn-record", "LinkedIn": "https://..."}

_FAQ_ITEMS = [
    ("What is The Burn Record?",
     "The Burn Record reads satellite fire detections for any country, month or custom area against "
     "that area's own historical baseline, so you can see whether a period was quieter or heavier than usual. "
     "It was made for the 2026 NASA Space Apps Challenge."),
    ("Where does the data come from?",
     "Fire detections come from NASA FIRMS (MODIS and VIIRS active-fire products). Country boundaries are from "
     "Natural Earth, and the base maps are from Esri and OpenStreetMap contributors."),
    ("What is a detection (hotspot)?",
     "A detection is a satellite pixel flagged as unusually hot. It is not always a wildfire: it can also be "
     "crop-residue burning, a gas flare or another heat source. Turn on *Vegetation fires only* in the sidebar "
     "(Data cleaning) to filter out static, non-vegetation heat sources."),
    ("How is each year rated?",
     "Each year is compared with the usual (median) complete year in the whole archive for the selected area. "
     "The date slider does not change these ratings. Partial years are shown but not rated."),
    ("Why are the sizes of years before 2012 only approximate?",
     "Before VIIRS began, only MODIS observed the area. MODIS counts are scaled to VIIRS-equivalent counts using the "
     "months when both sensors overlap, so early years are comparable but approximate."),
    ("What does harmonization do?",
     "It makes MODIS and VIIRS comparable in four steps: (1) filter low-confidence and non-vegetation detections "
     "per your sidebar settings, (2) divide each detection by the number of active satellites of its sensor on "
     "that date, (3) cross-calibrate MODIS to VIIRS using overlapping months, and (4) splice the two records "
     "without double counting."),
    ("Why does the map show fewer points than the detection count?",
     "The point map shows an evenly drawn sample so it stays fast. Switch *Map display* in the sidebar to "
     "*Density grid* to see the full counts."),
    ("How do I analyse a specific area?",
     "In the sidebar, under *Area of interest*, choose *Whole region*, *Draw on map* (draw a shape) or "
     "*Coordinates* (a bounding box, or a point and radius)."),
    ("How do I change the language?",
     "Use the language selector at the top of the sidebar. Translations are produced automatically, so some wording "
     "may not be perfect. Arabic also switches the layout to right-to-left."),
    ("Can I download the data?",
     "Yes. Go to *Method & data*, then *Data*, for the hotspots CSV, the monthly anomaly CSV and a written report."),
    ("Is this an official fire warning service?",
     "No. The Burn Record is an analysis tool built on public satellite data. In an emergency, follow your local "
     "authorities and official fire services."),
]

_GLOSSARY_ITEMS = [
    ("Hotspot / detection", "A satellite pixel flagged as unusually hot, which usually indicates a fire."),
    ("MODIS", "A sensor on NASA's Terra and Aqua satellites with roughly 1 km pixels; it provides the long record back to 2000."),
    ("VIIRS", "A newer sensor on the Suomi NPP and NOAA-20/21 satellites with roughly 375 m pixels, so it sees smaller fires."),
    ("FRP (Fire Radiative Power)", "The heat a fire gives off, in megawatts (MW). It is a measure of fire intensity, not size."),
    ("Anomaly", "How far a period is from what is usual for the same time of year, usually shown as a percentage."),
    ("Usual year (median)", "The middle value across all complete years; it is the baseline each year is compared with."),
    ("Baseline", "The historical record used to decide what counts as quieter or heavier than usual."),
    ("Harmonization", "The processing that makes MODIS and VIIRS counts comparable so one long record can be read."),
    ("Density grid", "A map view that counts all detections per grid cell instead of showing a sample of points."),
    ("Static heat source", "A heat source that is not a vegetation fire, such as a gas flare or cement kiln."),
    ("Confidence", "The satellite's own rating of how likely a detection is a real fire; low-confidence ones can be dropped."),
]


def _help_match(query, *texts):
    """True if the query appears in any text (also checks the translated text when not in English)."""
    needle = (query or "").strip().lower()
    if not needle:
        return True
    hay = " ".join(texts).lower()
    if needle in hay:
        return True
    if _current_language() != "en":
        try:
            hay_t = " ".join(_translate_text(t) for t in texts).lower()
            return needle in hay_t
        except Exception:
            return False
    return False


def render_help_faq():
    st.markdown("Quick answers to common questions about the data and how to read the page.")
    query = st.text_input("Search the FAQ", placeholder="Type a keyword…", key="faq_search")
    shown = 0
    for question, answer in _FAQ_ITEMS:
        if _help_match(query, question, answer):
            shown += 1
            with st.expander(question):
                st.markdown(answer)
    if not shown:
        st.info("No questions match your search. Try another word, or use Contact us.")


def render_help_video():
    if HELP_VIDEO_URL.strip():
        st.video(HELP_VIDEO_URL.strip())
        st.caption("A short walkthrough of the page and how to read it.")
    else:
        st.info("The video guide is coming soon.")


def render_help_contact():
    from urllib.parse import quote
    st.markdown("Questions, bug reports or ideas? We would like to hear from you.")
    if CONTACT_EMAIL.strip():
        st.markdown(f"**Email:** {CONTACT_EMAIL.strip()}")
    for name, url in CONTACT_LINKS.items():
        st.link_button(name, url)
    if not CONTACT_EMAIL.strip() and not CONTACT_LINKS:
        st.info("Contact details will be added soon.")
        return
    if CONTACT_EMAIL.strip():
        topics = ["Question", "Bug report", "Feature suggestion", "Data issue", "Other"]
        with st.form("contact_form", clear_on_submit=False):
            who = st.text_input("Your name (optional)", key="contact_name")
            topic = st.selectbox("Topic", topics, key="contact_topic")
            msg = st.text_area("Message", key="contact_msg", height=140)
            sent = st.form_submit_button("Prepare email")
        if sent:
            if not msg.strip():
                st.warning("Please write a message first.")
            else:
                body = f"{msg.strip()}\n\n— {who.strip() or 'Anonymous'}"
                href = f"mailto:{CONTACT_EMAIL.strip()}?subject={quote('The Burn Record: ' + str(topic))}&body={quote(body)}"
                st.link_button("Open in my email app", href)
                st.caption("This opens your own email app with the message filled in; nothing is sent from this page.")


def render_help_glossary():
    st.markdown("Plain-language definitions of the terms used across the page.")
    query = st.text_input("Search the glossary", placeholder="Type a term…", key="glossary_search")
    shown = 0
    for term, meaning in _GLOSSARY_ITEMS:
        if _help_match(query, term, meaning):
            shown += 1
            st.markdown(f"**{term}** — {meaning}")
    if not shown:
        st.info("No terms match your search.")


def render_overview():
    with st.expander("How to read this page", expanded=False):
        st.markdown(
            "- **Stripes** rate every year against the usual (median) year: orange is heavier, purple is quieter.\n"
            "- **Verdict** compares the latest month in the record with the same days in every earlier year.\n"
            "- **Map** shows the harmonized record; draw an area or type coordinates in the sidebar to focus on it.\n"
            "- **Harmonization**: MODIS (2000-2012) is scaled to VIIRS and spliced, so the sensor of origin "
            "no longer matters. See *Method & data* for the numbers behind it.\n"
            "- **Downloads**: hotspots CSV, monthly anomaly CSV, and a written report are under *Method & data > Data*."
        )
    render_stripes(verdicts, title="Every year at a glance")
    st.caption(
        "One stripe per year. Orange marks heavier fire years than usual, purple marks quieter years, "
        "and dark grey-green sits near the median. Hover any stripe for its verdict."
    )

    # Field notes derived from the live region/AOI data
    with st.expander("Field notes", expanded=True):
        render_field_notes(field_notes)

    right, left = st.columns([8, 4], gap="large")

    with left:
        st.markdown(
            f'<div class="region-head">'
            f'<span class="title">{escape(region_text)}</span>'
            f'<span class="span">{d0:%Y}–{d1:%Y}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if status is not None:
            if status["median"] > 0:
                ratio_txt = f"{current / status['median']:.1f}× the median ({fmt(status['median'])})"
            else:
                ratio_txt = "where the median year had none"
            badge = LEVEL_LABELS.get(status["level"], "Status")
            st.markdown(
                f'<div class="verdict {status["level"]}">'
                f'<div class="verdict-meta">{escape(badge)} · Rank {status["rank"]} of {status["n"]}</div>'
                f'<div class="verdict-head">{HERO_LINES[status["level"]]}</div>'
                f'<div class="verdict-body">{calendar.month_name[lm]} 1–{last_day}, {ly}: {fmt(current)} detections, '
                f"{ratio_txt} for the same days across the {len(hist)} earlier years. "
                f"That is higher than {status['pct']:.0f}% of those years.</div></div>",
                unsafe_allow_html=True,
            )

        a, b = st.columns(2)
        a.metric(
            "Hotspots detected",
            fmt(S["n_rows"]),
            help="Individual detections kept after quality filters and the MODIS/VIIRS splice.",
        )
        b.metric(
            "Peak month",
            calendar.month_name[int(med_by_month.idxmax())] if med_by_month.notna().any() else "n/a",
            help="Calendar month with the highest median across complete months.",
        )
        c, d = st.columns(2)
        label = f"{calendar.month_abbr[lm]} {ly}, days 1–{last_day}"
        if status is not None:
            d.metric(
                label,
                fmt(current),
                delta=f"{current - status['median']:+,.0f} vs median",
                delta_color="inverse",
                help=f"Median of the same days in earlier years: {fmt(status['median'])}.",
            )
        else:
            d.metric(label, fmt(current))
        if trend_h is not None:
            st.metric(
                "Annual trend",
                f"{trend_h[0]:+.1f}% / yr",
                help=f"Theil-Sen slope over {len(full_years)} complete years, relative to the median year.",
            )
        else:
            st.metric("Annual trend", "n/a", help="Needs at least five complete years in the selected range.")

        with st.expander("More numbers", expanded=False):
            m1, m2 = st.columns(2)
            m1.metric("Harmonized total", fmt(S["w_sum"]),
                      help="VIIRS-equivalent detections: per-satellite normalized, MODIS scaled.")
            m2.metric("Latest data", f"{dmax:%d %b %Y}")
        if has_frp and S["frp_sum"] > 0:
            fr1, fr2 = st.columns(2)
            fr1.metric(
                "Total FRP",
                f"{S['frp_sum']:,.0f} MW",
                help="Sum of per-detection fire radiative power (MW) across the period, "
                "averaged over the active satellite constellation. An intensity proxy, "
                "not a burned-area measurement.",
            )
            fr2.metric(
                "Peak detection",
                f"{S['frp_max']:,.0f} MW",
                help="Largest single-detection FRP in the period — often a major fire front "
                "or an industrial heat source.",
            )

        if med_by_month.notna().any() and med_by_month.max() > 0:
            top = float(med_by_month.max())
            cells = []
            for mo in range(1, 13):
                v = med_by_month.get(mo, np.nan)
                frac = 0.0 if pd.isna(v) else float(v) / top
                ring = "box-shadow: inset 0 0 0 2px #e0e0e0;" if mo == lm else ""
                ink = "#121212" if frac > 0.56 else "#e0e0e0"
                tip = f"{calendar.month_name[mo]}: median {fmt(0 if pd.isna(v) else v)} detections"
                cells.append(
                    f'<div class="ribbon-cell" title="{tip}" style="background: rgba(240,100,40,{0.08 + 0.88 * frac:.2f});'
                    f' color: {ink}; {ring}">{calendar.month_abbr[mo]}</div>'
                )
            st.markdown(
                '<div class="ribbon-title">When this area usually burns</div>'
                f'<div class="ribbon">{"".join(cells)}</div>'
                '<p class="note" style="margin-top:.4rem">Median detections per calendar month across complete '
                "years. The outlined cell marks the latest month in the archive.</p>",
                unsafe_allow_html=True,
            )

        if info["has_both"]:
            ci = info["factor_ci"]
            ci_txt = f" (range {ci[0]:.2f}–{ci[1]:.2f})" if ci else ""
            st.caption(
                f"MODIS scaled ×{info['factor']:.2f}{ci_txt} to VIIRS-equivalent from {info['n_valid']} "
                f"overlap months (fit through {calib_year}). {fmt(info['n_final'])} of {fmt(info['n_raw'])} detections kept."
            )
        if nrt_recent:
            st.caption(
                "The tail of this record may be near-real-time (NRT) detections rather than the "
                "standard reprocessed product, so the most recent weeks carry extra uncertainty."
            )

    with right:
        years_all = S["years_present"]
        m_ctrl1, m_ctrl2 = st.columns([3, 1], gap="small")
        m_ctrl1.caption(
            "Filter the map by year or months. Summary figures on the left always cover the full period."
        )
        peak_3 = (
            sorted(int(m) for m in med_by_month.dropna().nlargest(3).index)
            if med_by_month.notna().any() and med_by_month.max() > 0
            else list(range(1, 13))
        )
        if m_ctrl2.button("Peak season", key=f"peak_btn_{match}_{aoi_key}", help="Isolate the 3 busiest calendar months on the map"):
            st.session_state["map_months"] = peak_3
            st.rerun()

        year_pick = st.select_slider(
            "Year on the map",
            options=["All years"] + years_all,
            value="All years",
            key=f"map_year_{match}_{years_all[0]}_{years_all[-1]}_{aoi_key}",
        )
        month_opts = list(range(1, 13))
        st.session_state.setdefault("map_months", month_opts)
        if hasattr(st, "pills"):
            month_pick = st.pills(
                "Months on the map",
                month_opts,
                selection_mode="multi",
                format_func=lambda mo: calendar.month_abbr[mo],
                key="map_months",
            )
        else:
            month_pick = st.multiselect(
                "Months on the map",
                month_opts,
                format_func=lambda mo: calendar.month_abbr[mo],
                key="map_months",
            )
        month_pick = list(month_pick or month_opts)

        msub = sub
        if year_pick != "All years":
            msub = msub[msub["year"] == year_pick]
        if len(month_pick) < 12:
            msub = msub[msub["month"].isin(month_pick)]
        tag = hashlib.md5(f"{year_pick}-{sorted(month_pick)}".encode()).hexdigest()[:6]
        if msub.empty:
            st.info("No detections in that window. Try another year or more months.")
            render_map(None, tag)
        else:
            if len(msub) < len(sub):
                st.caption(f"{fmt(len(msub))} detections in this map window.")
            render_map(msub, tag)

    if alert_days is not None and len(alert_days):
        with st.expander(f"Unusual activity days — top {len(alert_days)} across the archive", expanded=False):
            st.dataframe(alert_days, hide_index=True)
            st.caption(
                "Days where detections ran at least 2× (and 10+ detections) the median of the "
                "same day-of-year across other complete years. Computed over the whole record "
                "for the current area and filters, so it stays meaningful for short date ranges. "
                "A spike can mean a real outbreak, a sensor artefact, or persistent industrial heat."
            )


def month_row(piv, y):
    """One year's twelve monthly values, or an all-empty row if that year is absent."""
    if piv is not None and y in piv.index:
        return piv.loc[y].astype(float)
    return pd.Series(np.nan, index=range(1, 13))


@st.cache_data(show_spinner=False, max_entries=6)
def daily_series(skey):
    """Weighted detections per calendar day for the selected area and period."""
    return get_sub(*skey).groupby("acq_date")["weight"].sum()


def render_daily_calendar(skey, years_present, ramp, widget_key, data_lo, data_hi):
    """Burning calendar at day resolution: weeks run across, weekdays run down.

    Days outside the loaded record are left blank; days inside it with no
    detections show as zero, so "quiet" is never confused with "no data"."""
    years_present = list(years_present)
    if not years_present:
        return
    ds = daily_series(skey)
    if ds.empty:
        return
    st.markdown('<div class="ribbon-title">Daily burning calendar</div>', unsafe_allow_html=True)
    if len(years_present) > 1:
        year = st.select_slider(
            "Year for the daily calendar",
            options=years_present,
            value=years_present[-1],
            key=widget_key,
        )
    else:
        year = years_present[0]

    days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    lo = max(pd.Timestamp(skey[7]), pd.Timestamp(data_lo))
    hi = min(pd.Timestamp(skey[8]), pd.Timestamp(data_hi))
    inside = np.asarray((days >= lo) & (days <= hi))
    vals = ds.reindex(days).fillna(0.0).to_numpy(float)
    vals = np.where(inside, vals, np.nan)

    first = days[0].weekday()
    pos = np.arange(len(days))
    week = (pos + first) // 7
    wday = days.weekday.to_numpy()
    n_weeks = int(week.max()) + 1
    z = np.full((7, n_weeks), np.nan)
    txt = np.full((7, n_weeks), "", dtype=object)
    z[wday, week] = vals
    for d, w_, v in zip(days, week, vals):
        label = "no data" if np.isnan(v) else f"{v:,.0f} detections"
        txt[d.weekday(), w_] = f"{d:%a %d %b %Y}: {label}"

    pos_vals = z[np.isfinite(z) & (z > 0)]
    zmax = max(float(np.percentile(pos_vals, 98)), 1.0) if pos_vals.size else 1.0
    tick_w = [(pd.Timestamp(year, m, 1).dayofyear - 1 + first) // 7 for m in range(1, 13)]

    fig = go.Figure(
        go.Heatmap(
            z=z,
            text=txt,
            hovertemplate="%{text}<extra></extra>",
            colorscale=ramp,
            zmin=0,
            zmax=zmax,
            xgap=2,
            ygap=2,
            colorbar=dict(title=None, thickness=10, tickfont=dict(color="#8f8f8f")),
        )
    )
    fig.update_yaxes(autorange="reversed", tickmode="array", tickvals=[0, 2, 4],
                     ticktext=["Mon", "Wed", "Fri"], showgrid=False)
    fig.update_xaxes(tickmode="array", tickvals=tick_w,
                     ticktext=[calendar.month_abbr[m] for m in range(1, 13)], showgrid=False)
    show(tidy(fig, f"Every day of {year}", 250), f"daycal-{widget_key}-{year}")
    st.caption(
        "One cell per day (VIIRS-equivalent detections). The colour scale is capped at the 98th "
        "percentile so a single extreme day does not wash out the rest of the season. "
        "Blank cells are outside the loaded record, not zero fire."
    )


@st.cache_data(show_spinner=False, max_entries=6)
def build_briefing_pdf(report_text: str, title: str) -> bytes:
    """Render a compact PDF briefing; ReportLab is imported only when this export is requested."""
    from io import BytesIO
    from reportlab.lib import colors as pdf_colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm, title=title,
        author="The Burn Record",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="BriefingTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=20, leading=24, alignment=TA_LEFT, textColor=pdf_colors.HexColor("#263746"),
        spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="BriefingH2", parent=styles["Heading2"], fontSize=13, leading=16,
        textColor=pdf_colors.HexColor("#31566f"), spaceBefore=10, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="BriefingBody", parent=styles["BodyText"], fontSize=9, leading=13,
        spaceAfter=4, textColor=pdf_colors.HexColor("#25313a"),
    ))
    styles.add(ParagraphStyle(
        name="BriefingBullet", parent=styles["BodyText"], fontSize=9, leading=13,
        leftIndent=12, firstLineIndent=-8, spaceAfter=3,
        textColor=pdf_colors.HexColor("#25313a"),
    ))
    story = [Paragraph(escape(title), styles["BriefingTitle"]),
             Paragraph("NASA Space Apps Challenge 2026 · Regional fire-activity summary", styles["BriefingBody"]),
             Spacer(1, 5)]
    for raw_line in report_text.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 3))
        elif line.startswith("# "):
            continue  # title is already rendered above
        elif line.startswith("## "):
            story.append(Paragraph(escape(line[3:]), styles["BriefingH2"]))
        elif line.startswith("- "):
            story.append(Paragraph("&#8226; " + escape(line[2:]), styles["BriefingBullet"]))
        else:
            story.append(Paragraph(escape(line), styles["BriefingBody"]))

    def footer(canvas, _doc):
        canvas.saveState()
        canvas.setStrokeColor(pdf_colors.HexColor("#d8e0e5"))
        canvas.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(pdf_colors.HexColor("#6c7b86"))
        canvas.drawString(18 * mm, 8 * mm, "The Burn Record · NASA FIRMS MODIS / VIIRS")
        canvas.drawRightString(A4[0] - 18 * mm, 8 * mm, f"Page {_doc.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


def _tr_batch(texts: list[str]) -> dict[str, str]:
    """Translate a batch of strings in the active language and return raw->translated mapping."""
    lang = _current_language()
    if lang == "en" or not texts:
        return {t: t for t in texts}
    unique = list(dict.fromkeys(t for t in texts if isinstance(t, str) and t.strip()))
    translated = _translate_visible_parts(unique, lang)
    return dict(zip(unique, translated))


def _translate_markdown_lines(lines_list: list[str], target_language: str) -> list[str]:
    """Translate Markdown briefing lines while preserving '# ', '## ', and '- ' prefixes."""
    if not lines_list or target_language == "en":
        return list(lines_list)
    prefixes = []
    bodies = []
    for raw in lines_list:
        if raw.startswith("## "):
            prefixes.append("## ")
            bodies.append(raw[3:])
        elif raw.startswith("# "):
            prefixes.append("# ")
            bodies.append(raw[2:])
        elif raw.startswith("- "):
            prefixes.append("- ")
            bodies.append(raw[2:])
        else:
            prefixes.append("")
            bodies.append(raw)
    translated_bodies = _translate_visible_parts(bodies, target_language)
    return [p + b for p, b in zip(prefixes, translated_bodies)]


def _svg_fire_stripes(verdicts_list: list, title: str, lbl_quiet: str, lbl_heavy: str) -> str:
    """Render warming-style annual fire stripes as sharp inline vector SVG."""
    if not verdicts_list:
        return ""
    w, h = 720, 108
    pad_x, top_y, bar_h = 16, 26, 48
    n = len(verdicts_list)
    bw = (w - 2 * pad_x) / max(n, 1)
    rects = []
    labels = []
    step = max(1, n // 8)
    for i, v in enumerate(verdicts_list):
        x = pad_x + i * bw
        clr = stripe_color(v["ratio"]) if v.get("ratio") is not None else "#9aa5b1"
        yr = v.get("year", "")
        rects.append(
            f'<rect x="{x:.1f}" y="{top_y}" width="{max(bw - 0.8, 1.5):.1f}" height="{bar_h}" fill="{clr}" rx="1.5"/>'
        )
        if i == 0 or i == n - 1 or i % step == 0:
            labels.append(
                f'<text x="{x + bw / 2:.1f}" y="{top_y + bar_h + 15}" text-anchor="middle" '
                f'font-size="9.5" fill="#52606d">{escape(str(yr))}</text>'
            )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;max-width:100%;height:auto">'
        f'<text x="{pad_x}" y="16" font-size="11.5" font-weight="700" fill="#1f2933">{escape(title)}</text>'
        f'<text x="{w - pad_x}" y="16" text-anchor="end" font-size="9.5" fill="#52606d">'
        f'{escape(lbl_quiet)} ◀ ■ ■ ■ ▶ {escape(lbl_heavy)}</text>'
        + "".join(rects)
        + "".join(labels)
        + "</svg>"
    )


def _svg_annual_bars(years_list, values_list, title: str, unit_label: str, bar_color: str = "#d95d24") -> str:
    """Render an annual bar chart as crisp vector SVG for A4 print/PDF reports."""
    if not years_list or not values_list:
        return ""
    vals = [max(float(v), 0.0) for v in values_list]
    vmax = max(vals) if vals else 0.0
    if vmax <= 0:
        return ""
    w, h = 720, 175
    pl, pr, pt, pb = 54, 16, 28, 30
    cw = w - pl - pr
    ch = h - pt - pb
    n = len(vals)
    bw = cw / max(n, 1)
    grid = []
    for frac in (0.0, 0.5, 1.0):
        gy = pt + ch * (1.0 - frac)
        gv = vmax * frac
        g_txt = f"{gv:,.0f}" if vmax >= 10 else f"{gv:,.1f}"
        grid.append(f'<line x1="{pl}" y1="{gy:.1f}" x2="{w - pr}" y2="{gy:.1f}" stroke="#e4e7eb" stroke-width="1"/>')
        grid.append(
            f'<text x="{pl - 6}" y="{gy + 3:.1f}" text-anchor="end" font-size="9" fill="#616e7c">{g_txt}</text>'
        )
    bars = []
    xticks = []
    step = max(1, n // 9)
    for i, (yr, val) in enumerate(zip(years_list, vals)):
        bh = (val / vmax) * ch
        x = pl + i * bw + bw * 0.14
        rw = max(bw * 0.72, 2.0)
        y = pt + ch - bh
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{rw:.1f}" height="{bh:.1f}" fill="{bar_color}" rx="1.5"/>')
        if i == 0 or i == n - 1 or i % step == 0:
            xticks.append(
                f'<text x="{x + rw / 2:.1f}" y="{pt + ch + 15}" text-anchor="middle" '
                f'font-size="9" fill="#52606d">{escape(str(yr))}</text>'
            )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;max-width:100%;height:auto">'
        f'<text x="{pl}" y="16" font-size="11.5" font-weight="700" fill="#1f2933">{escape(title)}</text>'
        f'<text x="{w - pr}" y="16" text-anchor="end" font-size="9.5" fill="#616e7c">{escape(unit_label)}</text>'
        + "".join(grid)
        + "".join(bars)
        + "".join(xticks)
        + "</svg>"
    )


def build_situation_report_html(
    *,
    region_text: str,
    d0,
    d1,
    aoi_area,
    S: dict,
    info: dict,
    carbon_res: dict | None = None,
) -> str:
    """Generate a self-contained, multilingual, RTL-aware printable A4 HTML situation report."""
    lang = _current_language()
    is_rtl = lang in _RTL_LANGUAGES
    direction = "rtl" if is_rtl else "ltr"

    area_label = f"Custom area (~{aoi_area:,.0f} km²)" if aoi_area is not None else "Whole region"
    sensor_str = ", ".join(S.get("sensors_present") or []) or "NASA FIRMS"
    status_obj = S.get("status")
    trend_h = S.get("trend_h")
    verdicts_list = S.get("verdicts") or []
    alert_df = S.get("alert_days")
    notes = S.get("field_notes") or []

    raw_strings = [
        "The Burn Record",
        "Situation Report",
        "Print / Save as PDF",
        "Use your browser's Print dialog and choose Save as PDF for exact A4 typography.",
        "Executive summary",
        "Analysis period",
        "Geographic scope",
        "Active sensors",
        "Generated",
        "Harmonized detections",
        "Current standing",
        "Long-term trend",
        "Estimated CO₂",
        "Estimated PM2.5 smoke",
        "Dry biomass burned",
        "Passenger cars equivalent",
        "Annual Fire Stripes",
        "Quieter",
        "Heavier",
        "Annual Harmonized Fire Detections",
        "VIIRS-equivalent detections / year",
        "Carbon & Smoke Estimate",
        "Annual Estimated CO₂ Emissions",
        "kt CO₂ / year",
        "Top Historical Anomaly Days",
        "Date",
        "Detections",
        "Historical typical",
        "Anomaly ratio",
        "Interpretation Notes",
        "Important Limitations",
        "Hotspot detections are satellite observations, not fire perimeters or confirmed burned area.",
        "Carbon and PM2.5 outputs are FRE-based model estimates with a ±35% structural uncertainty envelope.",
        "Cloud cover, canopy shielding, orbital drift, and overpass timing influence satellite fire counts.",
        "Source: NASA FIRMS (MODIS Terra/Aqua & VIIRS SNPP/NOAA-20/NOAA-21) · Built with The Burn Record.",
        area_label,
        "Not enough complete years",
        "No FRP column available",
        "per year (Theil–Sen)",
        "cars / year",
        "Fuel preset",
        "Overpass window",
        "Uncertainty band",
    ]

    status_headline = "Baseline available"
    status_detail = ""
    if status_obj is not None:
        lm_name = calendar.month_name[int(S["lm"])]
        status_headline = status_obj["label"]
        status_detail = (
            f"{lm_name} through day {S['last_day']}: {S['current']:,.0f} vs "
            f"{status_obj['median']:,.0f} median ({ordinal(status_obj['rank'])} highest of {status_obj['n']})."
        )
        raw_strings.extend([status_headline, status_detail])
    else:
        raw_strings.append(status_headline)

    if carbon_res is not None:
        raw_strings.extend([carbon_res["fuel_preset"], carbon_res["fuel_desc"]])

    for n in notes:
        raw_strings.extend([str(n.get("tag", "")), str(n.get("head", "")), str(n.get("body", ""))])

    tmap = _tr_batch(raw_strings)
    tr = lambda s: tmap.get(s, s)

    det_val = f"{S['w_sum']:,.0f}"
    det_sub = f"{S['n_rows']:,} raw records"
    trend_val = f"{trend_h[0]:+.1f}%" if trend_h is not None else "—"
    trend_sub = (
        f"{len(S['full_years'])} yrs · {tr('per year (Theil–Sen)')}"
        if trend_h is not None else tr("Not enough complete years")
    )

    stripes_svg = _svg_fire_stripes(
        verdicts_list,
        tr("Annual Fire Stripes"),
        tr("Quieter"),
        tr("Heavier"),
    )
    ann_tot = S.get("annual_total")
    det_svg = ""
    if ann_tot is not None and len(ann_tot):
        det_svg = _svg_annual_bars(
            list(ann_tot.index),
            list(ann_tot.values),
            tr("Annual Harmonized Fire Detections"),
            tr("VIIRS-equivalent detections / year"),
            bar_color="#d95d24",
        )

    carbon_section_html = ""
    if carbon_res is not None:
        co2_svg = _svg_annual_bars(
            list(carbon_res["annual"]["year"]),
            list(carbon_res["annual"]["co2_kt"]),
            tr("Annual Estimated CO₂ Emissions"),
            tr("kt CO₂ / year"),
            bar_color="#3b6e8c",
        )
        co2_main = _fmt_mass_t(carbon_res["co2_t"])
        co2_rng = f"{_fmt_mass_t(carbon_res['co2_lo_t'])} – {_fmt_mass_t(carbon_res['co2_hi_t'])}"
        pm_main = _fmt_mass_t(carbon_res["pm25_t"])
        pm_rng = f"{_fmt_mass_t(carbon_res['pm25_lo_t'])} – {_fmt_mass_t(carbon_res['pm25_hi_t'])}"
        dm_main = _fmt_mass_t(carbon_res["dm_kt"] * 1e3)
        cars_main = f"{carbon_res['cars_eq']:,.0f}"
        carbon_section_html = f"""
        <section class="panel">
          <h2>{escape(tr("Carbon & Smoke Estimate"))}</h2>
          <p class="meta-line">
            <b>{escape(tr("Fuel preset"))}:</b> {escape(tr(carbon_res["fuel_preset"]))} ({escape(tr(carbon_res["fuel_desc"]))}) ·
            <b>{escape(tr("Overpass window"))}:</b> {carbon_res["duration_h"]:.2g} h ·
            <b>CR:</b> {carbon_res["cr_kg_mj"]:.3f} kg/MJ ·
            <b>{escape(tr("Uncertainty band"))}:</b> ±{int(CARBON_UNCERTAINTY * 100)}%
          </p>
          <div class="kpi-grid">
            <div class="kpi"><div class="kpi-lbl">{escape(tr("Estimated CO₂"))}</div><div class="kpi-val">{escape(co2_main)}</div><div class="kpi-sub">{escape(co2_rng)}</div></div>
            <div class="kpi"><div class="kpi-lbl">{escape(tr("Estimated PM2.5 smoke"))}</div><div class="kpi-val">{escape(pm_main)}</div><div class="kpi-sub">{escape(pm_rng)}</div></div>
            <div class="kpi"><div class="kpi-lbl">{escape(tr("Dry biomass burned"))}</div><div class="kpi-val">{escape(dm_main)}</div><div class="kpi-sub">FRE {carbon_res["fre_tj"]:,.1f} TJ</div></div>
            <div class="kpi"><div class="kpi-lbl">{escape(tr("Passenger cars equivalent"))}</div><div class="kpi-val">{escape(cars_main)}</div><div class="kpi-sub">{escape(tr("cars / year"))}</div></div>
          </div>
          <div class="chart-wrap">{co2_svg}</div>
        </section>
        """

    alerts_html = ""
    if alert_df is not None and len(alert_df):
        rows_html = []
        for row in alert_df.head(5).itertuples(index=False):
            rows_html.append(
                f"<tr><td>{escape(str(row[0]))}</td>"
                f"<td class='num'>{int(row[1]):,}</td>"
                f"<td class='num'>{int(row[2]):,}</td>"
                f"<td class='num'>{escape(str(row[3]))}</td></tr>"
            )
        alerts_html = f"""
        <section class="panel">
          <h2>{escape(tr("Top Historical Anomaly Days"))}</h2>
          <table>
            <thead><tr>
              <th>{escape(tr("Date"))}</th>
              <th class="num">{escape(tr("Detections"))}</th>
              <th class="num">{escape(tr("Historical typical"))}</th>
              <th class="num">{escape(tr("Anomaly ratio"))}</th>
            </tr></thead>
            <tbody>{"".join(rows_html)}</tbody>
          </table>
        </section>
        """

    notes_html = ""
    if notes:
        items = "".join(
            f"<li><b>{escape(tr(str(n.get('tag', ''))))} — {escape(tr(str(n.get('head', ''))))}:</b> "
            f"{escape(tr(str(n.get('body', ''))))}</li>"
            for n in notes
        )
        notes_html = f"""
        <section class="panel">
          <h2>{escape(tr("Interpretation Notes"))}</h2>
          <ul class="notes">{items}</ul>
        </section>
        """

    gen_stamp = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    co2_kpi_val = _fmt_mass_t(carbon_res["co2_t"]) if carbon_res is not None else "—"
    co2_kpi_sub = (
        f"±{int(CARBON_UNCERTAINTY * 100)}% · {_fmt_mass_t(carbon_res['pm25_t'])} PM2.5"
        if carbon_res is not None else tr("No FRP column available")
    )

    return f"""<!DOCTYPE html>
<html lang="{escape(lang)}" dir="{direction}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(tr("The Burn Record"))} — {escape(region_text)} ({escape(tr("Situation Report"))})</title>
<style>
  @page {{ size: A4; margin: 12mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px; background: #f4f6f8; color: #1f2933;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Tahoma, "Noto Sans Arabic", Arial, sans-serif;
    line-height: 1.45; font-size: 13px;
  }}
  .toolbar {{
    max-width: 820px; margin: 0 auto 14px; display: flex; align-items: center;
    justify-content: space-between; gap: 12px; background: #1f2d3a; color: #f8fafc;
    padding: 10px 16px; border-radius: 8px;
  }}
  .toolbar span {{ font-size: 12px; opacity: 0.9; }}
  .print-btn {{
    background: #f06428; color: #fff; border: none; border-radius: 6px;
    padding: 8px 16px; font-weight: 700; font-size: 13px; cursor: pointer; white-space: nowrap;
  }}
  .print-btn:hover {{ background: #d9531e; }}
  .sheet {{
    max-width: 820px; margin: 0 auto; background: #ffffff;
    border-radius: 10px; box-shadow: 0 4px 20px rgba(15,23,42,0.08);
    overflow: hidden;
  }}
  .masthead {{
    background: linear-gradient(135deg, #1a2836 0%, #2a4054 100%);
    color: #ffffff; padding: 22px 26px 18px;
  }}
  .eyebrow {{ font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: #fb923c; font-weight: 700; }}
  .masthead h1 {{ margin: 4px 0 6px; font-size: 24px; line-height: 1.2; }}
  .meta-grid {{
    display: flex; flex-wrap: wrap; gap: 10px 22px; font-size: 11.5px; color: #d9e2ec; margin-top: 8px;
  }}
  .content {{ padding: 18px 24px 22px; }}
  .panel {{ margin-bottom: 16px; break-inside: avoid; }}
  h2 {{
    font-size: 14px; color: #1f3a52; margin: 0 0 8px; padding-bottom: 4px;
    border-bottom: 1.5px solid #e4e7eb;
  }}
  .meta-line {{ margin: 0 0 10px; font-size: 11.5px; color: #52606d; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 12px;
  }}
  .kpi {{
    background: #f8fafc; border: 1px solid #e4e7eb; border-radius: 8px; padding: 10px 12px;
  }}
  .kpi-lbl {{ font-size: 10.5px; color: #616e7c; font-weight: 600; }}
  .kpi-val {{ font-size: 18px; font-weight: 800; color: #102a43; margin: 3px 0 2px; }}
  .kpi-sub {{ font-size: 10.5px; color: #52606d; }}
  .chart-wrap {{
    background: #fbfcfd; border: 1px solid #e4e7eb; border-radius: 8px; padding: 10px; margin-bottom: 10px;
    direction: ltr;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 6px 8px; border-bottom: 1px solid #e4e7eb; text-align: inherit; }}
  th {{ background: #f1f5f9; color: #334e68; font-weight: 700; font-size: 11px; }}
  .num {{ font-variant-numeric: tabular-nums; }}
  ul.notes {{ margin: 4px 0 0; padding-inline-start: 18px; }}
  ul.notes li {{ margin-bottom: 5px; font-size: 12px; color: #334e68; }}
  .footer {{
    border-top: 1px solid #d9e2ec; background: #f8fafc; padding: 12px 24px;
    font-size: 10.5px; color: #616e7c;
  }}
  .footer ul {{ margin: 4px 0 6px; padding-inline-start: 16px; }}
  .footer li {{ margin-bottom: 2px; }}
  @media print {{
    body {{ background: #ffffff; padding: 0; }}
    .no-print {{ display: none !important; }}
    .sheet {{ box-shadow: none; border-radius: 0; max-width: 100%; }}
  }}
</style>
</head>
<body>
  <div class="toolbar no-print">
    <span>{escape(tr("Use your browser's Print dialog and choose Save as PDF for exact A4 typography."))}</span>
    <button class="print-btn" onclick="window.print()">{escape(tr("Print / Save as PDF"))}</button>
  </div>
  <article class="sheet">
    <header class="masthead">
      <div class="eyebrow">{escape(tr("The Burn Record"))} · {escape(tr("Situation Report"))}</div>
      <h1>{escape(region_text)}</h1>
      <div class="meta-grid">
        <span><b>{escape(tr("Analysis period"))}:</b> {escape(str(d0))} → {escape(str(d1))}</span>
        <span><b>{escape(tr("Geographic scope"))}:</b> {escape(tr(area_label))}</span>
        <span><b>{escape(tr("Active sensors"))}:</b> {escape(sensor_str)}</span>
        <span><b>{escape(tr("Generated"))}:</b> {escape(gen_stamp)}</span>
      </div>
    </header>
    <div class="content">
      <section class="panel">
        <h2>{escape(tr("Executive summary"))}</h2>
        <div class="kpi-grid">
          <div class="kpi"><div class="kpi-lbl">{escape(tr("Harmonized detections"))}</div><div class="kpi-val">{escape(det_val)}</div><div class="kpi-sub">{escape(det_sub)}</div></div>
          <div class="kpi"><div class="kpi-lbl">{escape(tr("Current standing"))}</div><div class="kpi-val" style="font-size:15px">{escape(tr(status_headline))}</div><div class="kpi-sub">{escape(tr(status_detail))}</div></div>
          <div class="kpi"><div class="kpi-lbl">{escape(tr("Long-term trend"))}</div><div class="kpi-val">{escape(trend_val)}</div><div class="kpi-sub">{escape(trend_sub)}</div></div>
          <div class="kpi"><div class="kpi-lbl">{escape(tr("Estimated CO₂"))}</div><div class="kpi-val">{escape(co2_kpi_val)}</div><div class="kpi-sub">{escape(co2_kpi_sub)}</div></div>
        </div>
        {f'<div class="chart-wrap">{stripes_svg}</div>' if stripes_svg else ''}
        {f'<div class="chart-wrap">{det_svg}</div>' if det_svg else ''}
      </section>
      {carbon_section_html}
      {alerts_html}
      {notes_html}
    </div>
    <footer class="footer">
      <b>{escape(tr("Important Limitations"))}</b>
      <ul>
        <li>{escape(tr("Hotspot detections are satellite observations, not fire perimeters or confirmed burned area."))}</li>
        <li>{escape(tr("Carbon and PM2.5 outputs are FRE-based model estimates with a ±35% structural uncertainty envelope."))}</li>
        <li>{escape(tr("Cloud cover, canopy shielding, orbital drift, and overpass timing influence satellite fire counts."))}</li>
      </ul>
      <div>{escape(tr("Source: NASA FIRMS (MODIS Terra/Aqua & VIIRS SNPP/NOAA-20/NOAA-21) · Built with The Burn Record."))}</div>
    </footer>
  </article>
</body>
</html>"""



# ===========================================================================
# New tabs: Fire Events, Hotspot Persistence, Season Timing, Intensity (FRP),
# Forecast Scorecard. Compute lives in extra_analysis.py.
# ===========================================================================
import extra_analysis as ea


@st.cache_resource(show_spinner="Grouping detections into fire events\u2026", max_entries=4)
def xt_events(skey, cell, gap, min_det):
    return ea.cluster_events(get_sub(*skey), cell, gap, min_det)


@st.cache_data(show_spinner="Measuring how often each place burns\u2026", max_entries=4)
def xt_persistence(skey, years):
    return ea.persistence(get_sub(*skey), years)


@st.cache_data(show_spinner="Measuring season timing\u2026", max_entries=4)
def xt_season(skey, start_m):
    return ea.season_rows(get_sub(*skey), start_m)


@st.cache_data(show_spinner="Analysing fire intensity\u2026", max_entries=4)
def xt_frp(skey):
    return ea.frp_analysis(get_sub(*skey))


@st.cache_data(show_spinner="Replaying past forecasts\u2026", max_entries=6)
def xt_scorecard(skey, steps, n_test):
    y = ea.monthly_for_score(get_sub(*skey))
    rows = ea.scorecard_rows(y, steps, n_test)
    return None if rows is None else (rows, ea.score_metrics(rows))


def xt_cell_map(grid, vcol, cell, legend, tips, key, cmap_name="YlOrRd", vmin=0.0, log=False):
    """Choropleth of grid cells. `tips` maps tooltip label -> column of preformatted text."""
    m = base_map(style)
    vals = grid[vcol].to_numpy(float)
    vmax = max(float(vals.max()), vmin + 1e-9)
    if log and (vals > 0).any():
        lo = max(float(vals[vals > 0].min()), 1e-3)
        norm = colors.LogNorm(vmin=lo, vmax=max(vmax, lo * 1.5), clip=True)
    else:
        norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    cmap = colormaps[cmap_name]
    labels = list(tips)
    cols = [grid[tips[k]].astype(str).to_numpy() for k in labels]
    feats = []
    for i, (la, lo_, v) in enumerate(zip(grid["glat"], grid["glon"], vals)):
        props = {"color": colors.to_hex(cmap(0.15 + 0.85 * float(norm(max(v, 1e-9)))))}
        props.update({f"t{j}": cols[j][i] for j in range(len(labels))})
        feats.append(_cell_feature(float(la), float(lo_), cell / 2, props))
    folium.GeoJson(
        {"type": "FeatureCollection", "features": feats},
        style_function=lambda f: {"fillColor": f["properties"]["color"], "fillOpacity": 0.74, "weight": 0},
        tooltip=folium.GeoJsonTooltip(fields=[f"t{j}" for j in range(len(labels))], aliases=labels),
    ).add_to(m)
    ramp = ", ".join(colors.to_hex(cmap(t)) for t in np.linspace(0.15, 1.0, 6))
    m.get_root().html.add_child(folium.Element(
        f'<div style="{MAP_LEGEND_STYLE}"><div style="color:#8f8f8f;font-size:10px;margin-bottom:4px;">'
        f'{escape(legend)}</div><div style="display:flex;align-items:center;gap:8px;"><span>Low</span>'
        f'<span style="width:92px;height:7px;border-radius:2px;background:linear-gradient(90deg,{ramp});'
        f'display:inline-block;"></span><span>High</span></div></div>'))
    if aoi_poly is not None:
        bx0, by0, bx1, by1 = aoi_poly.bounds
        _set_view(m, by0, bx0, by1, bx1, 900, 560)
    elif bbox:
        _set_view(m, bbox[0], bbox[2], bbox[1], bbox[3], 900, 560)
    else:
        _set_view(m, grid["glat"].min(), grid["glon"].min(), grid["glat"].max(), grid["glon"].max(), 900, 560)
    m.get_root().html.add_child(folium.Element(ATTRIBUTION_FIX))
    st_folium(m, height=560, use_container_width=True, returned_objects=[], key=key)


# ------------------------------------------------------------------ Fire Events
@st.cache_data(show_spinner=False, max_entries=32)
def xt_event_points(skey, lat0, lat1, lon0, lon1, start_ns, end_ns, max_pts=3000):
    """Detections inside one fire event's footprint and dates (replay map)."""
    full = get_sub(*skey)
    start, end = pd.Timestamp(start_ns), pd.Timestamp(end_ns)
    mask = ((full["latitude"] >= lat0) & (full["latitude"] <= lat1)
            & (full["longitude"] >= lon0) & (full["longitude"] <= lon1)
            & (full["acq_date"] >= start) & (full["acq_date"] <= end))
    pts = full.loc[mask, ["latitude", "longitude", "acq_date"]]
    if len(pts) > max_pts:
        pts = pts.sample(max_pts, random_state=0)
    return pts.reset_index(drop=True)


def render_fire_events(skey):
    st.markdown(
        '<p class="lede">One fire produces hundreds of detections. This tab links detections that are '
        "close together in space and on consecutive days into single <b>fire events</b>, so you can "
        "rank the biggest and longest-lasting ones.</p>",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    link = c1.select_slider("Link distance", ["Tight (~2 km)", "Standard (~4 km)", "Loose (~9 km)"],
                            value="Standard (~4 km)", key="ev_link")
    gap = c2.select_slider("Max quiet gap (days)", [0, 1, 2, 3, 5], value=1, key="ev_gap",
                           help="Detections separated by more days than this start a new event.")
    min_det = c3.select_slider("Minimum detections", [3, 5, 10, 25, 50], value=10, key="ev_min")
    cell = {"Tight (~2 km)": 0.01, "Standard (~4 km)": 0.02, "Loose (~9 km)": 0.04}[link]

    tab, stats = xt_events(skey, cell, gap, min_det)
    if tab is None:
        st.info(stats)
        return
    if tab.empty:
        st.info("No events reach that minimum size. Lower the minimum detections.")
        return

    big = tab.iloc[0]
    long_ = tab.loc[tab["days"].idxmax()]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fire events", fmt(len(tab)), help=f"Out of {fmt(stats['n_events_all'])} clusters before the size filter.")
    m2.metric("Detections in events", f"{stats['n_in_events'] / max(stats['n_det'], 1) * 100:.0f}%",
              help="Share of all detections that belong to an event of at least the minimum size.")
    m3.metric("Largest event", f"{fmt(big['n'])} detections", delta=f"{big['start']:%d %b %Y}", delta_color="off")
    m4.metric("Longest event", f"{int(long_['days'])} days", delta=f"{long_['start']:%d %b %Y}", delta_color="off")

    per_year = tab.assign(year=tab["start"].dt.year).groupby("year").agg(events=("n", "size"), detections=("n", "sum"))
    fig = go.Figure(go.Bar(x=per_year.index, y=per_year["events"], marker_color="#f06428", name="Events"))
    fig.update_xaxes(dtick=2)
    show(tidy(fig, "Fire events per year (by start date)", 300), "ev_year")

    top = tab.head(25).copy()
    shown = pd.DataFrame({
        "Rank": top["rank"], "Start": top["start"].dt.strftime("%Y-%m-%d"), "End": top["end"].dt.strftime("%Y-%m-%d"),
        "Days": top["days"], "Detections": top["n"], "Footprint (km²)": top["area_km2"].round(1),
        "Peak FRP (MW)": top["frp_peak"].round(0), "Lat": top["lat"].round(3), "Lon": top["lon"].round(3),
    })
    st.markdown("**Biggest events**")
    st.dataframe(shown, hide_index=True)
    st.download_button("All events (CSV)", tab.drop(columns=["lat0", "lat1", "lon0", "lon1"]).to_csv(index=False).encode(),
                       file_name=f"{slug(match, canon)}_fire_events.csv", mime="text/csv")

    pick = st.selectbox(
        "Replay an event on the map", list(top["rank"]),
        format_func=lambda r: f"#{r} · {top.loc[top['rank'] == r, 'start'].iloc[0]:%d %b %Y} · "
                              f"{int(top.loc[top['rank'] == r, 'n'].iloc[0]):,} detections",
        key=f"ev_pick_{match}_{aoi_key}",
    )
    ev = top[top["rank"] == pick].iloc[0]
    pad = cell
    pts = xt_event_points(
        skey, float(ev["lat0"]) - pad, float(ev["lat1"]) + pad,
        float(ev["lon0"]) - pad, float(ev["lon1"]) + pad,
        pd.Timestamp(ev["start"]).value, pd.Timestamp(ev["end"]).value,
    )
    span = max((ev["end"] - ev["start"]).days, 1)
    cmap = colormaps["plasma"]
    feats = [
        _point_feature(float(la), float(lo_), colors.to_hex(cmap((d - ev["start"]).days / span)), f"{d:%d %b %Y}")
        for la, lo_, d in zip(pts["latitude"], pts["longitude"], pts["acq_date"])
    ]
    m = base_map(style)
    grp = folium.FeatureGroup(name="Event")
    _add_point_layer(grp, feats, 0.8)
    grp.add_to(m)
    m.get_root().html.add_child(folium.Element(
        f'<div style="{MAP_LEGEND_STYLE}">Colour = day of the event: '
        f'<span style="color:{colors.to_hex(cmap(0.0))}">●</span> {ev["start"]:%d %b} → '
        f'<span style="color:{colors.to_hex(cmap(1.0))}">●</span> {ev["end"]:%d %b %Y}</div>'))
    _set_view(m, ev["lat0"] - pad, ev["lon0"] - pad, ev["lat1"] + pad, ev["lon1"] + pad, 900, 480)
    m.get_root().html.add_child(folium.Element(ATTRIBUTION_FIX))
    st_folium(m, height=480, use_container_width=True, returned_objects=[],
              key=f"evmap-{match}-{style}-{aoi_key}-{pick}-{cell}-{gap}-{min_det}")
    st.caption(
        "Events are built from the harmonized record, so they reflect your sidebar filters and date range. "
        "Detections are grouped by proximity, not by fire perimeter, so two fires that touch will merge. "
        "Footprint counts occupied grid cells and is a rough size, not burned area. Events from the MODIS "
        "era (1 km pixels) are coarser than VIIRS-era events."
    )


# ------------------------------------------------------------ Hotspot Persistence
def render_persistence(skey):
    st.markdown(
        '<p class="lede">Which places burn <b>year after year</b>, and which only burn occasionally? '
        "Recurring burns often mean agriculture or managed land. A one-off flare-up looks very different "
        "from a place that burns almost every year.</p>",
        unsafe_allow_html=True,
    )
    years = tuple(full_years) if len(full_years) >= 3 else tuple(S["years_present"])
    res = xt_persistence(skey, years)
    if res is None:
        st.info("This tab needs at least three years of data in the selected period.")
        return
    g, cell, n_years = res["grid"], res["cell"], res["n_years"]

    min_y = st.slider("Show cells that burned in at least this many years", 1, max(2, n_years), min(2, n_years),
                      key=f"pers_min_{match}_{aoi_key}")
    shown = g[g["years_burned"] >= min_y].copy()
    tot_w = float(g["w"].sum())
    chronic = g[g["cls"] == ea.PERSIST_CLASSES[0][1]]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Active cells", fmt(len(g)), help=f"~{cell:g}° grid cells with at least one detection in {n_years} years.")
    m2.metric("Chronic cells", f"{len(chronic) / max(len(g), 1) * 100:.0f}%", help="Cells that burn in 80%+ of years.")
    m3.metric("Detections from chronic cells", f"{chronic['w'].sum() / max(tot_w, 1e-9) * 100:.0f}%")
    m4.metric("Years analysed", n_years)

    order = [c for _, c in ea.PERSIST_CLASSES]
    cls_share = pd.DataFrame({
        "Share of cells": [(g["cls"] == c).mean() * 100 for c in order],
        "Share of detections": [g.loc[g["cls"] == c, "w"].sum() / max(tot_w, 1e-9) * 100 for c in order],
    }, index=order)
    fig = go.Figure()
    for col, clr in (("Share of cells", "#8f8f8f"), ("Share of detections", "#f06428")):
        fig.add_bar(y=order, x=cls_share[col], name=col, orientation="h", marker_color=clr)
    fig.update_layout(barmode="group")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(ticksuffix="%")
    show(tidy(fig, "Where the detections come from, by how often a place burns", 300), "pers_cls")

    if shown.empty:
        st.info("No cells meet that threshold.")
    else:
        shown["t_years"] = shown["years_burned"].astype(int).astype(str) + f" of {n_years}"
        shown["t_months"] = shown["months_active"].astype(int).astype(str)
        shown["t_det"] = shown["w"].round(0).astype(int).astype(str)
        xt_cell_map(shown, "persistence", cell, "SHARE OF YEARS WITH FIRE", 
                    {"Years burned": "t_years", "Months active": "t_months", "Detections (VIIRS-eq.)": "t_det"},
                    key=f"persmap-{match}-{style}-{aoi_key}-{min_y}", vmin=0.0)

    top = g.sort_values(["persistence", "w"], ascending=False).head(20)
    st.markdown("**Most persistent cells**")
    st.dataframe(pd.DataFrame({
        "Lat": top["glat"].round(3), "Lon": top["glon"].round(3),
        "Years burned": top["years_burned"].astype(int).astype(str) + f" of {n_years}",
        "Months active": top["months_active"].astype(int),
        "Detections (VIIRS-eq.)": top["w"].round(0).astype(int),
        "Note": np.where(top["year_round"], "Burns year-round: check for a static source", ""),
    }), hide_index=True)
    st.caption(
        "Counts complete years only. A cell that burns most years in most months can be a gas flare or "
        "industrial source rather than landscape fire; turning off the vegetation-only filter in the "
        "sidebar will show FIRMS-tagged ones. Persistence says how often fire is seen, not how big it is."
    )


# ---------------------------------------------------------------- Season Timing
def render_season_timing(skey):
    st.markdown(
        '<p class="lede">When does the fire season <b>start, peak, and end</b> each year, and is that '
        "timing drifting? Season start and end are the days when 10% and 90% of the year's detections "
        "have been recorded.</p>",
        unsafe_allow_html=True,
    )
    start_m = ea.quiet_start_month(med_by_month) if med_by_month.notna().any() else 1
    rows = xt_season(skey, start_m)
    if rows is None or rows.empty:
        st.info("Not enough complete fire years in the selected period to measure season timing.")
        return
    typ = lambda col: pd.Timestamp(2001, start_m, 1) + pd.Timedelta(days=int(rows[col].median()))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Typical start", f"{typ('start'):%d %b}")
    m2.metric("Typical peak", f"{typ('peak'):%d %b}")
    m3.metric("Typical end", f"{typ('end'):%d %b}")
    m4.metric("Typical length", f"{int(rows['length'].median())} days")

    tv, tt = ea.month_ticks(start_m)
    fig = go.Figure()
    fig.add_bar(y=rows["label"], x=rows["length"], base=rows["start"], orientation="h",
                marker_color="rgba(240,100,40,0.55)", name="Season (10%–90% of detections)",
                customdata=np.stack([rows["start_date"].dt.strftime("%d %b"), rows["end_date"].dt.strftime("%d %b")], axis=1),
                hovertemplate="%{y}: %{customdata[0]} → %{customdata[1]}<extra></extra>")
    fig.add_scatter(y=rows["label"], x=rows["peak"], mode="markers", name="Peak",
                    marker=dict(color="#e0e0e0", size=7, line=dict(color="#121212", width=1)),
                    customdata=rows["peak_date"].dt.strftime("%d %b"),
                    hovertemplate="%{y} peak: %{customdata}<extra></extra>")
    fig.update_xaxes(tickmode="array", tickvals=tv, ticktext=tt, range=[0, 366])
    fig.update_yaxes(type="category", autorange="reversed")
    show(tidy(fig, "Fire season by year", max(320, 22 * len(rows) + 120)), "season_gantt")

    tr = ea.season_trends(rows)
    if tr:
        st.markdown("**Is the timing shifting?**")
        c = st.columns(4)
        for col, (key_, name) in zip(c, (("start", "Start"), ("peak", "Peak"), ("end", "End"), ("length", "Length"))):
            t = tr[key_]
            sig = "significant" if t["p"] < 0.05 else "not significant"
            col.metric(name, f"{t['per_decade']:+.1f} days / decade", delta=f"p = {t['p']:.2f} ({sig})", delta_color="off")
        st.caption(
            "Theil-Sen slope with a Mann-Kendall test. With only a couple of decades of data, shifts of a few "
            "days per decade are usually within the noise, so treat anything marked 'not significant' as no "
            "detectable change."
        )
    else:
        st.caption("A drift test needs at least five complete fire years.")
    st.caption(
        f"A fire year runs from {calendar.month_name[start_m]} to {calendar.month_name[(start_m - 2) % 12 + 1]}, "
        "starting in the middle of the quietest months so a season that straddles New Year is not split. "
        "Only fire years fully inside the loaded record are shown."
    )
    st.dataframe(pd.DataFrame({
        "Fire year": rows["label"], "Start": rows["start_date"].dt.strftime("%d %b %Y"),
        "Peak": rows["peak_date"].dt.strftime("%d %b %Y"), "End": rows["end_date"].dt.strftime("%d %b %Y"),
        "Length (days)": rows["length"], "Detections (VIIRS-eq.)": rows["total"].round(0).astype(int),
    }), hide_index=True)


# ------------------------------------------------------------- Intensity (FRP)
def render_intensity(skey):
    st.markdown(
        '<p class="lede">Counts say how many fires were seen; <b>fire radiative power (FRP)</b> says how '
        "intensely they burned. FRP is measured in megawatts per detection.</p>",
        unsafe_allow_html=True,
    )
    if not has_frp:
        st.info("This archive has no FRP values, so intensity cannot be analysed.")
        return
    r = xt_frp(skey)
    if r is None:
        st.info("No detections with FRP in this area and period.")
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Median detection", f"{r['median']:.1f} MW")
    m2.metric("95th percentile", f"{r['p95']:.0f} MW")
    m3.metric("Strongest detection", f"{r['max']:,.0f} MW")
    m4.metric("Top 1% share of FRP", f"{r['top1_share'] * 100:.0f}%",
              help="How much of all FRP comes from the most intense 1% of detections.")

    ann = r["annual"]
    fig = go.Figure()
    for s in ann["sensor"].astype(str).unique():
        a = ann[ann["sensor"].astype(str) == s]
        clr = SENSOR_COLORS.get(s, OTHER_COLOR)
        fig.add_scatter(x=a["year"], y=a["median"], mode="lines+markers", name=f"{s} median", line=dict(color=clr, width=2))
        fig.add_scatter(x=a["year"], y=a["p95"], mode="lines", name=f"{s} 95th pct", line=dict(color=clr, width=1.5, dash="dot"))
    fig.update_xaxes(dtick=2)
    fig.update_yaxes(title="FRP per detection (MW)")
    show(tidy(fig, "Typical and extreme fire intensity by year", 340), "frp_annual")
    st.caption(
        "Each sensor is drawn separately on purpose. MODIS pixels cover about 1 km² and VIIRS about 0.14 km², "
        "so their FRP values are not directly comparable and the step between them is not a change in fire."
    )

    hfig = go.Figure()
    mids = np.sqrt(r["edges"][:-1] * r["edges"][1:])
    for s, h in r["hist"].items():
        hfig.add_bar(x=mids, y=h, name=s, marker_color=SENSOR_COLORS.get(s, OTHER_COLOR), opacity=0.8)
    hfig.update_layout(barmode="overlay")
    hfig.update_xaxes(type="log", title="FRP per detection (MW, log scale)")
    hfig.update_yaxes(title="Detections")
    show(tidy(hfig, "How intense are the detections?", 300), "frp_hist")

    which = st.radio("Map shows", ["Total FRP", "Strongest detection"], horizontal=True, key=f"frp_map_{match}")
    g = r["grid"].copy()
    col = "total" if which == "Total FRP" else "peak"
    g["t_val"] = g[col].round(0).astype(int).astype(str) + " MW"
    g["t_n"] = g["n"].astype(int).astype(str)
    xt_cell_map(g, col, r["cell"], which.upper() + " (MW)", {which: "t_val", "Detections": "t_n"},
                key=f"frpmap-{match}-{style}-{aoi_key}-{col}", log=True)

    top = r["top"]
    st.markdown("**Most intense detections**")
    st.dataframe(pd.DataFrame({
        "Date": top["acq_date"].dt.strftime("%Y-%m-%d"), "Sensor": top["sensor"].astype(str),
        "FRP (MW)": top["frp"].round(0).astype(int), "Lat": top["latitude"].round(3), "Lon": top["longitude"].round(3),
    }), hide_index=True)
    st.caption("Very high single values can be industrial heat sources. Turn on the vegetation-only filter in "
               "the sidebar to exclude FIRMS-tagged ones. FRP is an intensity measure, not burned area.")


# ------------------------------------------------------------ Carbon & Smoke Estimator
def render_carbon_smoke(skey):
    st.markdown(
        '<p class="lede">Turn satellite <b>fire radiative power (FRP)</b> into estimated fire radiative energy (FRE), '
        "dry biomass consumed, <b>CO₂</b>, and <b>PM2.5 smoke</b> using published biomass-burning conversion factors.</p>",
        unsafe_allow_html=True,
    )
    if not has_frp:
        st.info("This archive has no FRP values, so carbon and smoke emissions cannot be estimated.")
        return

    c1, c2, c3 = st.columns([1.4, 1.1, 1.3])
    fuel_names = list(BIOME_EMISSION_FACTORS.keys())
    st.session_state.setdefault("carbon_fuel_preset", fuel_names[0])
    fuel_preset = c1.selectbox(
        "Fuel biome preset",
        fuel_names,
        key="carbon_fuel_preset",
        help="Emission factors (g pollutant per kg dry matter burned) from Andreae (2019).",
    )
    st.session_state.setdefault("carbon_duration_h", 1.0)
    duration_h = c2.slider(
        "Effective overpass duration (hours)",
        min_value=0.5,
        max_value=3.0,
        step=0.25,
        key="carbon_duration_h",
        help="Assumed active-flame integration window per constellation-normalized overpass detection.",
    )
    cr_labels = list(CARBON_CR_OPTIONS.keys())
    st.session_state.setdefault("carbon_cr_mode", cr_labels[0])
    cr_label = c3.radio(
        "Combustion conversion factor",
        cr_labels,
        key="carbon_cr_mode",
        help="Dry matter burned per megajoule of Fire Radiative Energy (Wooster et al., 2005; Freeborn et al., 2008).",
    )
    cr_val = CARBON_CR_OPTIONS.get(cr_label, WOOSTER_CR)

    res = compute_carbon_smoke(skey, fuel_preset, float(duration_h), float(cr_val))
    if res is None:
        st.info("No positive FRP detections in this area and period.")
        return

    st.caption(
        f"Fuel profile: {res['fuel_desc']} · Emission factors: "
        f"CO₂ {res['ef']['co2']:,.0f} g/kg, PM2.5 {res['ef']['pm25']:.1f} g/kg, "
        f"CO {res['ef']['co']:.0f} g/kg, CH₄ {res['ef']['ch4']:.1f} g/kg."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Estimated CO₂",
        _fmt_mass_t(res["co2_t"]),
        delta=f"{_fmt_mass_t(res['co2_lo_t'])} – {_fmt_mass_t(res['co2_hi_t'])}",
        delta_color="off",
        help="Central estimate with ±35% structural uncertainty envelope.",
    )
    k2.metric(
        "Estimated PM2.5 smoke",
        _fmt_mass_t(res["pm25_t"]),
        delta=f"{_fmt_mass_t(res['pm25_lo_t'])} – {_fmt_mass_t(res['pm25_hi_t'])}",
        delta_color="off",
        help="Fine particulate matter (< 2.5 µm) with ±35% uncertainty band.",
    )
    k3.metric(
        "Dry biomass burned",
        _fmt_mass_t(res["dm_kt"] * 1e3),
        delta=f"FRE {res['fre_tj']:,.1f} TJ",
        delta_color="off",
    )
    k4.metric(
        "Passenger cars equivalent",
        f"{res['cars_eq']:,.0f}",
        delta=f"~{res['flights_eq']:,.0f} short flights",
        delta_color="off",
        help="Equivalent annual emissions of average passenger vehicles (4.6 t CO₂/yr) or short-haul flights (0.5 t CO₂).",
    )

    if res["peak_day"] is not None:
        st.info(
            f"Peak smoke day: **{res['peak_day']:%Y-%m-%d}** "
            f"(~{_fmt_mass_t(res['peak_day_pm25_t'])} PM2.5 and ~{_fmt_mass_t(res['peak_day_co2_t'])} CO₂). "
            f"The busiest 5% of fire days generated **{res['top5_smoke_share']:.0f}%** of total estimated PM2.5 smoke."
        )

    ann = res["annual"]
    fig_co2 = go.Figure()
    fig_co2.add_scatter(
        x=ann["year"], y=ann["co2_hi_kt"], mode="lines",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    )
    fig_co2.add_scatter(
        x=ann["year"], y=ann["co2_lo_kt"], mode="lines",
        line=dict(width=0), fill="tonexty", fillcolor="rgba(59, 110, 140, 0.18)",
        name="±35% uncertainty band",
    )
    fig_co2.add_bar(
        x=ann["year"], y=ann["co2_kt"],
        name="Estimated CO₂ (kt)",
        marker_color="#3b6e8c", opacity=0.88,
    )
    if len(ann) >= 3:
        med_co2 = float(ann["co2_kt"].median())
        fig_co2.add_hline(
            y=med_co2, line_dash="dot", line_color="#f06428",
            annotation_text=f"Median: {med_co2:,.1f} kt",
        )
    fig_co2.update_xaxes(dtick=2)
    fig_co2.update_yaxes(title="Estimated CO₂ (kt)")
    show(tidy(fig_co2, "Annual estimated CO₂ emissions with uncertainty band", 350), "carbon_annual_co2")

    mon = res["monthly"]
    fig_pm = go.Figure()
    fig_pm.add_bar(
        x=mon["month_name"], y=mon["pm25_t"],
        name="PM2.5 smoke (t)",
        marker_color="#f06428", opacity=0.88,
        text=[f"{p:.0f}%" if p >= 4 else "" for p in mon["pm25_share_pct"]],
        textposition="outside",
    )
    fig_pm.update_yaxes(title="Estimated PM2.5 (metric tons)")
    show(tidy(fig_pm, "Seasonal PM2.5 smoke burden by calendar month", 310), "carbon_monthly_pm25")

    sc1, sc2 = st.columns(2)
    sc1.metric("Estimated carbon monoxide (CO)", _fmt_mass_t(res["co_t"]))
    sc2.metric("Estimated methane (CH₄)", _fmt_mass_t(res["ch4_t"]))

    top = res["top_days"]
    st.markdown("**Top 10 highest-emission fire days**")
    top_disp = pd.DataFrame({
        "Date": top["acq_date"].dt.strftime("%Y-%m-%d"),
        "Detections": top["n"].astype(int),
        "FRE (TJ)": top["fre_tj"].round(2),
        "CO₂ (t)": top["co2_t"].round(0).astype(int),
        "PM2.5 (t)": top["pm25_t"].round(1),
    })
    st.dataframe(top_disp, hide_index=True, use_container_width=True)

    ann_csv = ann[["year", "n", "fre_tj", "dm_kt", "co2_kt", "co2_lo_kt", "co2_hi_kt", "pm25_t", "co_t", "ch4_t"]].to_csv(index=False)
    st.download_button(
        "Download emissions CSV",
        data=ann_csv.encode("utf-8"),
        file_name=f"{slug(match, canon)}_carbon_smoke_annual.csv",
        mime="text/csv",
        key=f"dl_carbon_{match}_{aoi_key}",
    )

    with st.expander("Method & uncertainty notes"):
        st.markdown(
            "- **Formula:** $\\text{FRE (MJ)} = \\sum \\text{FRP}_w \\times \\Delta t_{\\text{eff}}$; "
            "$\\text{Dry Matter (kg)} = \\text{FRE} \\times CR$; "
            "$\\text{Emissions (t)} = \\text{DM} \\times EF / 10^6$.\n"
            "- **Constellation normalization:** Uses `frp_w` (averaged across active overlapping satellites via `w0` "
            "without applying MODIS→VIIRS count scaling).\n"
            "- **References:** Wooster et al. (2005, *JGR*) for $CR = 0.368\\text{ kg MJ}^{-1}$; "
            "Freeborn et al. (2008) for the $0.411\\text{ kg MJ}^{-1}$ midpoint; "
            "Andreae (2019, *ACP*) for biome-specific emission factors.\n"
            "- **Caveats:** Polar-orbiting satellites sample a fire only a few times per day, and clouds or dense canopy "
            "can attenuate FRP. Treat outputs as order-of-magnitude relative indicators rather than ground-verified inventories."
        )


# ------------------------------------------------------------ Forecast Scorecard
def render_scorecard(skey):
    st.markdown(
        '<p class="lede">How good is the forecast? This replays it in the past: at each earlier month it '
        "uses only the data available then, predicts ahead, and compares the result with what actually "
        "happened. It is scored against simple baselines.</p>",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    steps = c1.select_slider("Months ahead", [1, 2, 3, 6], value=1, key="sc_steps")
    n_test = c2.select_slider("Months to test", [12, 24, 36, 48], value=36, key="sc_n")
    res = xt_scorecard(skey, steps, n_test)
    if res is None:
        st.info("Not enough history to replay past forecasts (needs about 3 years).")
        return
    rows, met = res
    mdl = met[met["Method"] == "Forecast model"].iloc[0]
    sea = met[met["Method"] == "Seasonal average only"]
    cover = float(((rows["actual"] >= rows["low"]) & (rows["actual"] <= rows["high"])).mean())

    skill = None
    if len(sea) and sea.iloc[0]["MAE"] > 0:
        skill = 1 - mdl["MAE"] / sea.iloc[0]["MAE"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Typical miss (WAPE)", f"{mdl['WAPE'] * 100:.0f}%", help="Total absolute error divided by total detections.")
    m2.metric("Bias", f"{mdl['Bias'] * 100:+.0f}%", help="Positive = forecasts run too high on average.")
    m3.metric("Beats seasonal average by", "n/a" if skill is None else f"{skill * 100:+.0f}%",
              help="Reduction in mean absolute error versus just predicting the usual value for that month.")
    m4.metric("80% interval coverage", f"{cover * 100:.0f}%", help="Share of months the actual value fell inside the band. Aim: about 80%.")

    if skill is not None:
        if skill > 0.05:
            verdict = "The forecast model does better than simply using the usual value for each month."
        elif skill < -0.05:
            verdict = "The forecast model does worse than simply using the usual value for each month, so treat its trend term with caution."
        else:
            verdict = "The forecast model is about as good as using the usual value for each month: seasonality does most of the work here."
        st.markdown(f"**Verdict:** {verdict}")

    fig = go.Figure()
    fig.add_scatter(x=rows["month"], y=rows["high"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=rows["month"], y=rows["low"], mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor="rgba(240,100,40,0.18)", name="80% interval", hoverinfo="skip")
    fig.add_scatter(x=rows["month"], y=rows["seasonal"], mode="lines", name="Seasonal average",
                    line=dict(color=OTHER_COLOR, dash="dash", width=1.5))
    fig.add_scatter(x=rows["month"], y=rows["model"], mode="lines", name="Forecast", line=dict(color="#f06428", width=2))
    fig.add_scatter(x=rows["month"], y=rows["actual"], mode="lines+markers", name="What happened",
                    line=dict(color=VIIRS_COLOR, width=2.5), marker=dict(size=5))
    show(tidy(fig, f"Forecast made {steps} month{'s' if steps > 1 else ''} ahead vs reality", 360), "sc_chart")

    show_m = met.copy()
    show_m["Mean error (detections)"] = show_m["MAE"].round(0).astype(int)
    show_m["Typical miss"] = (show_m["WAPE"] * 100).round(0).astype(int).astype(str) + "%"
    show_m["Bias"] = (show_m["Bias"] * 100).round(0).astype(int).map(lambda v: f"{v:+d}%")
    show_m["Months tested"] = show_m["n"]
    st.dataframe(show_m[["Method", "Mean error (detections)", "Typical miss", "Bias", "Months tested"]], hide_index=True)
    st.caption(
        "This replays the same model the Forecast tab uses (seasonal median plus a Theil-Sen drift) on your "
        "current filters and date range. A partial first or last month is left out. Small errors in busy "
        "months matter less than the same error in quiet ones, which is why the typical miss is expressed "
        "against total detections. The model uses no weather, so unusual droughts or wind events are not "
        "anticipated."
    )


# Main workspace
if sub is not None:
    with report_box:
        st.markdown('<div class="sb-label">Situation report (Print / PDF)</div>', unsafe_allow_html=True)
        with st.expander("Export report", expanded=False):
            _sb_fuel = st.session_state.get("carbon_fuel_preset", "Savanna & Grassland")
            _sb_dur = float(st.session_state.get("carbon_duration_h", 1.0))
            _sb_cr_lbl = st.session_state.get("carbon_cr_mode", "Wooster et al. (0.368 kg/MJ)")
            _sb_cr = CARBON_CR_OPTIONS.get(_sb_cr_lbl, WOOSTER_CR)
            _sb_carbon = compute_carbon_smoke(skey, _sb_fuel, _sb_dur, _sb_cr) if has_frp else None
            _sb_html = build_situation_report_html(
                region_text=region_text, d0=d0, d1=d1, aoi_area=aoi_area,
                S=S, info=info, carbon_res=_sb_carbon,
            )
            st.download_button(
                "Download printable report (HTML → PDF)",
                data=_sb_html.encode("utf-8"),
                file_name=f"{slug(match, canon)}_situation_report.html",
                mime="text/html",
                use_container_width=True,
                key=f"sb_sitrep_{match}_{aoi_key}_{_current_language()}",
            )
            st.caption("Open the downloaded file in any browser and click Print / Save as PDF. Fully translated with vector charts and Arabic RTL support.")
    # Section nav: only the active section's body executes on each rerun,
    # which keeps the heavy tabs (timelapse, predict) from slowing every click.
    _key_of = {"Overview": "overview", "Year by year": "year",
               "Calendar & clock": "cal", "Trends & pacing": "trend",
               "Timelapse": "time", "Compare": "compare", "Forecast": "forecast",
               "Early Warning Center": "early-warning",
               "Critical Periods Explorer": "critical-periods",
               "Sensor Reliability": "sensor-quality",
               "Response Briefing": "briefing",
               "Recent activity & sources": "pred",
               "Harmonization": "harm", "Data": "data",
               "Fire Events": "events", "Hotspot Persistence": "persistence",
               "Season Timing": "season-timing", "Intensity (FRP)": "intensity",
               "Carbon & Smoke": "carbon",
               "Forecast Scorecard": "scorecard",
               "FAQ": "faq", "Video guide": "video", "Contact us": "contact", "Glossary": "glossary"}
    _label_of = {v: k for k, v in _key_of.items()}
    _nav_labels = ["Overview", "Year by year", "Patterns", "Timelapse", "Compare", "Forecast", "Analysis & Insights", "Method & data", "Help"]
    _sub_map = {"Patterns": ["Calendar & clock", "Trends & pacing", "Fire Events", "Hotspot Persistence",
                            "Season Timing", "Intensity (FRP)", "Carbon & Smoke"],
                "Forecast": ["Forecast", "Forecast Scorecard"],
                "Analysis & Insights": ["Early Warning Center", "Critical Periods Explorer", "Sensor Reliability", "Response Briefing"],
                "Method & data": ["Recent activity & sources", "Harmonization", "Data"],
                "Help": ["FAQ", "Video guide", "Contact us", "Glossary"]}
    _qp = st.query_params.get("tab", "overview")
    _start = _label_of.get(_qp, "Overview")
    _parent = next((p for p, subs in _sub_map.items() if _start in subs), _start)
    _nav_i = _nav_labels.index(_parent)
    st.session_state.setdefault("section_nav", _parent)
    _top = None
    if hasattr(st, "pills"):
        _top = st.pills("Section", _nav_labels, selection_mode="single",
                        key="section_nav", label_visibility="collapsed")
        if isinstance(_top, (list, tuple)):
            _top = _top[0] if _top else _nav_labels[_nav_i]
    else:
        _top = st.radio("Section", _nav_labels,
                        index=_nav_i,
                        horizontal=True, label_visibility="collapsed", key="section_nav")
    _nav_pick = _top if _top in _nav_labels else _nav_labels[_nav_i]
    if _nav_pick in _sub_map:
        _subs = _sub_map[_nav_pick]
        _sk = "sub_" + _nav_pick
        # Always keep one sub-tab selected and highlighted. Before, the first sub-tab was
        # shown without being highlighted (so clicking it looked like it did nothing), and
        # clicking the selected one deselected it.
        if st.session_state.get(_sk) not in _subs:
            _fallback = st.session_state.get("_last_" + _sk)
            if _fallback not in _subs:
                _fallback = _start if _start in _subs else _subs[0]
            st.session_state[_sk] = _fallback
        _pk = st.pills(" ", _subs, selection_mode="single", key=_sk,
                       label_visibility="collapsed")
        if isinstance(_pk, (list, tuple)):
            _pk = _pk[0] if _pk else None
        _sel = _pk if _pk in _subs else st.session_state.get("_last_" + _sk, _subs[0])
        st.session_state["_last_" + _sk] = _sel
    else:
        _sel = _nav_pick
    _VALID = set(_key_of) | {"Patterns", "Analysis & Insights", "Method & data", "Help"}
    if _sel not in _VALID:
        _sel = "Overview"
    _tab_key = _key_of.get(_sel, "overview")
    if st.query_params.get("tab") != _tab_key:
        st.query_params["tab"] = _tab_key

    if _sel == "Overview":
        render_overview()

    elif _sel == "Year by year":
        st.markdown(
            f'<p class="lede">{escape(years_summary(verdicts, region_text, year_baseline))}</p>',
            unsafe_allow_html=True,
        )
        if not verdicts:
            st.info("There is no archive record for this area yet, so years cannot be rated.")
        else:
            opts = [v["year"] for v in verdicts]
            yc1, yc2 = st.columns([3, 1], gap="medium")
            pick = yc1.select_slider(
                "Year in focus",
                options=opts,
                value=opts[-1],
                key=f"year_pick_{match}_{aoi_key}_{opts[0]}_{opts[-1]}",
            )
            comp_opts = ["None"] + [str(y) for y in reversed(opts) if y != pick]
            comp_pick = yc2.selectbox("Compare with year", comp_opts, index=0, key=f"year_comp_{match}_{aoi_key}")
            if comp_pick not in comp_opts:
                comp_pick = "None"

            render_stripes(verdicts, title="Annual anomaly strip (selected year outlined)", active_year=pick)
            vy = vmap[pick]
            y_badge = LEVEL_LABELS.get(vy["level"], "Year verdict")
            rank_suffix = f" · Rank {vy['rank']} of {vy['n']}" if vy.get("rank") else ""
            st.markdown(
                f'<div class="verdict {vy["level"]}">'
                f'<div class="verdict-meta">{escape(y_badge)}{escape(rank_suffix)}</div>'
                f'<div class="verdict-head">{pick}: {escape(vy["headline"])}</div>'
                f'<div class="verdict-body">{escape(vy["detail"])}</div></div>',
                unsafe_allow_html=True,
            )

            # The verdicts cover the whole archive, so the chart reads the archive's
            # monthly table too (the date slider only covers part of it).
            mn = [calendar.month_abbr[c] for c in range(1, 13)]
            row = month_row(arch_cov, pick)
            qs = arch_full.quantile([0.25, 0.5, 0.75])
            mfig = go.Figure()
            if qs.notna().any().any():
                mfig.add_trace(
                    go.Scatter(x=mn, y=qs.loc[0.75].to_numpy(), mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
                )
                mfig.add_trace(
                    go.Scatter(
                        x=mn,
                        y=qs.loc[0.25].to_numpy(),
                        mode="lines",
                        line=dict(width=0),
                        fill="tonexty",
                        fillcolor="rgba(146,141,130,.18)",
                        name="Middle 50% of years",
                        hoverinfo="skip",
                    )
                )
                mfig.add_trace(
                    go.Scatter(
                        x=mn,
                        y=qs.loc[0.5].to_numpy(),
                        mode="lines",
                        line=dict(color=OTHER_COLOR, width=2, dash="dash"),
                        name="Usual month",
                    )
                )
            mfig.add_bar(x=mn, y=row.to_numpy(), name=str(pick), marker_color=LEVEL_COLORS[vy["level"]])
            if comp_pick != "None":
                cy = int(comp_pick)
                mfig.add_bar(
                    x=mn,
                    y=month_row(arch_cov, cy).to_numpy(),
                    name=str(cy),
                    marker_color="rgba(244,240,230,0.34)",
                )
                mfig.update_layout(barmode="group")

            chart_title = (
                f"{pick} vs {comp_pick} month by month"
                if comp_pick != "None"
                else f"{pick} month by month against the usual year"
            )
            show(tidy(mfig, chart_title, 340), "yearchart")

            cards = []
            for v in verdicts:
                active_cls = " active" if v["year"] == pick else ""
                cards.append(
                    f'<div class="yearcard {v["level"]}{active_cls}" title="{escape(v["detail"], quote=True)}">'
                    f'<div><div class="y">{v["year"]}</div><div class="h">{escape(v["headline"])}</div></div>'
                    f'<div class="s">{escape(v["short"])}</div></div>'
                )
            st.markdown(f'<div class="yeargrid">{"".join(cards)}</div>', unsafe_allow_html=True)
            st.caption(
                "Each year is rated against the usual (median) complete year in the whole archive for the "
                "selected area, so the date slider does not change these verdicts. Hover any card for the full breakdown."
            )

    elif _sel == "Calendar & clock":
        ca, cb = st.columns([2, 1])
        mode_c = ca.radio("Show", ["Detections", "Anomaly vs median"], horizontal=True, key="calmode")
        ramp = cb.selectbox(
            "Colour ramp",
            ["Inferno", "Viridis", "Cividis"],
            key="ramp",
            help="Perceptually uniform ramps readable with colour-vision deficiency.",
            disabled=mode_c != "Detections",
        )
        mnames = [calendar.month_abbr[c] for c in range(1, 13)]
        if mode_c == "Detections":
            heat_df = pivot_cov.copy()
            heat_df.columns = mnames
            heat = px.imshow(
                heat_df,
                color_continuous_scale=ramp,
                aspect="auto",
                labels=dict(x="Month", y="Year", color="Detections"),
            )
            heat.update_traces(texttemplate="%{z:.2~s}", textfont_size=9)
            heat_title = f"Monthly detections, {region_text}"
        else:
            anom = (pivot_full - med_by_month) / med_by_month.replace(0, np.nan) * 100
            anom.columns = mnames
            vals = np.abs(anom.to_numpy(float))
            lim = float(np.nanpercentile(vals, 95)) if np.isfinite(vals).any() else 100.0
            lim = min(max(lim, 50.0), 300.0)
            heat = px.imshow(
                anom,
                color_continuous_scale="PuOr_r",
                zmin=-lim,
                zmax=lim,
                aspect="auto",
                labels=dict(x="Month", y="Year", color="% vs median"),
            )
            heat.update_traces(texttemplate="%{z:+.0f}%", textfont_size=9)
            heat_title = f"Deviation from each calendar month's median, {region_text}"
        heat.update_yaxes(type="category", automargin=True, tickfont=dict(color="#8f8f8f"))
        heat.update_xaxes(automargin=True, tickfont=dict(color="#8f8f8f"))
        heat.update_layout(
            height=max(300, 30 * len(pivot_cov) + 140),
            margin=dict(l=6, r=6, t=56, b=8),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            title=dict(
                text=heat_title,
                x=0,
                xanchor="left",
                y=0.98,
                yanchor="top",
                yref="container",
                font=dict(size=14, color="#e0e0e0"),
            ),
            coloraxis_colorbar=dict(title=None, thickness=12, len=0.9, tickfont=dict(color="#8f8f8f")),
            hoverlabel=dict(
                bgcolor="#1e1e1e",
                bordercolor="rgba(244,240,230,0.28)",
                font=dict(size=12, family=FONT_PLOT, color="#e0e0e0"),
            ),
            font=dict(family=FONT_PLOT, size=12, color="#b8b8b8"),
        )
        show(heat, "calendar")
        st.caption(
            "Partial months at the edges of the range appear in the detections view and are "
            "left blank in the anomaly view. Anomaly colours: orange above the median, purple below."
        )

        render_daily_calendar(
            skey, S["years_present"], ramp, f"daycal_{match}_{aoi_key}",
            pd.Timestamp(info["dmin"]), pd.Timestamp(info["dmax"]),
        )

        # Diurnal solar clock chart if acq_time was present
        hp = hour_profile(skey)
        if hp is not None:
            hfig = go.Figure()
            for s, nm in (("MODIS", "MODIS"), ("VIIRS", "VIIRS"), ("UNKNOWN", "Other")):
                if s in hp.columns and hp[s].sum() > 0:
                    hfig.add_bar(
                        x=[f"{h:02d}:00" for h in range(24)],
                        y=hp[s].to_numpy(),
                        name=nm,
                        marker_color=SENSOR_COLORS[s],
                    )
            hfig.update_layout(barmode="stack")
            show(tidy(hfig, "24-hour local solar burn clock (sun-synchronous overpass timing)", 300), "diurnal")
            st.caption(
                "Approximate local solar hour derived from UTC acquisition time and longitude. "
                "Peaks reflect when fires are active during Terra (~10:30/22:30) and Aqua/VIIRS (~13:30/01:30) passes."
            )

        flat = (
            pivot_full.rename_axis("year")
            .reset_index()
            .melt(id_vars="year", var_name="month", value_name="n")
            .dropna()
        )
        tl, tr_ = st.columns(2)
        if not flat.empty:
            top_m = flat.nlargest(8, "n").copy()
            top_m["Month"] = [f"{calendar.month_abbr[int(a)]} {int(b)}" for a, b in zip(top_m["month"], top_m["year"])]
            top_m["Detections"] = top_m["n"].round(0).astype(int)
            top_m["Times the median"] = [
                f"{n / med_by_month[int(mo)]:.1f}×" if med_by_month[int(mo)] > 0 else "n/a"
                for n, mo in zip(top_m["n"], top_m["month"])
            ]
            tl.markdown("**Most active months**")
            tl.dataframe(top_m[["Month", "Detections", "Times the median"]], hide_index=True)
        if len(full_years) >= 1:
            top_y = annual_total.loc[full_years].nlargest(8)
            tr_.markdown("**Most active complete years**")
            tr_.dataframe(
                pd.DataFrame({"Year": top_y.index.astype(int), "Detections": top_y.round(0).astype(int).to_numpy()}),
                hide_index=True,
            )

        q = pivot_full.quantile([0.25, 0.5, 0.75])
        if q.notna().any().any():
            sc = go.Figure()
            sc.add_trace(
                go.Scatter(x=mnames, y=q.loc[0.75].to_numpy(), mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
            )
            sc.add_trace(
                go.Scatter(
                    x=mnames,
                    y=q.loc[0.25].to_numpy(),
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(146,141,130,.18)",
                    name="Middle 50% of years",
                    hoverinfo="skip",
                )
            )
            sc.add_trace(
                go.Scatter(x=mnames, y=q.loc[0.5].to_numpy(), mode="lines", line=dict(color=OTHER_COLOR, width=2), name="Median")
            )
            sc.add_trace(
                go.Scatter(
                    x=mnames,
                    y=pivot_cov.loc[last_y].to_numpy(),
                    mode="lines+markers",
                    line=dict(color=VIIRS_COLOR, width=2.5),
                    marker=dict(size=6),
                    name=str(last_y),
                )
            )
            show(tidy(sc, "Seasonal cycle against the latest year", 340), "season")

    elif _sel == "Trends & pacing":
        cmp_mode = st.selectbox(
            "Benchmark this period against",
            ["Nothing", "Same dates, previous year", "Median year, same months"],
            key=f"cmp_{match}_{aoi_key}",
            help="Adds a comparison baseline to the annual and monthly views below.",
        )

        ann = go.Figure()
        ci = info["factor_ci"]
        for s, nm in (("MODIS", "MODIS-derived"), ("VIIRS", "VIIRS"), ("UNKNOWN", "Unlabelled")):
            if s in annual_by_sensor:
                kw = {}
                if s == "MODIS" and ci and not scaling.startswith("By") and info["factor"] > 0:
                    v = annual_by_sensor[s]
                    kw["error_y"] = dict(
                        type="data",
                        symmetric=False,
                        thickness=1,
                        width=2,
                        array=(v * (ci[1] / info["factor"] - 1)).to_numpy(),
                        arrayminus=(v * (1 - ci[0] / info["factor"])).to_numpy(),
                    )
                ann.add_bar(
                    x=annual_by_sensor.index,
                    y=annual_by_sensor[s],
                    name=nm,
                    marker_color=SENSOR_COLORS[s],
                    **kw,
                )
        ann.update_layout(barmode="stack")
        if trend_h is not None:
            xs = np.array([min(full_years), max(full_years)])
            ann.add_scatter(
                x=xs,
                y=trend_h[1] * xs + trend_h[2],
                mode="lines",
                name="Trend (Theil-Sen)",
                line=dict(color=SAGE_COLOR, dash="dash", width=2),
            )
        ann.update_xaxes(dtick=2)
        show(tidy(ann, "Annual detections, VIIRS-equivalent (partial years included)"), "annual")
        if ci and not scaling.startswith("By"):
            st.caption("Whiskers on the MODIS-derived bars show the bootstrap range of the scaling factor.")
        trend_bits = []
        if trend_h is not None:
            trend_bits.append(f"all complete years {trend_h[0]:+.1f}%/yr")
        if trend_viirs is not None:
            trend_bits.append(
                f"VIIRS era only ({viirs_years[0]}+, {len(viirs_years)} yrs) {trend_viirs[0]:+.1f}%/yr"
            )
        if trend_bits:
            st.caption(
                "Theil-Sen trend — " + "; ".join(trend_bits) + ". "
                "The VIIRS-era figure uses only post-splice years, so it does not depend on the "
                "MODIS scaling factor; a large gap between the two is a red flag for calibration bias."
            )

        by_month_sel = S["monthly_agg"].groupby("month")["detections_viirs_equiv"].sum()
        if cmp_mode == "Same dates, previous year":
            d0p = (pd.Timestamp(d0) - pd.DateOffset(years=1)).date()
            d1p = (pd.Timestamp(d1) - pd.DateOffset(years=1)).date()
            _cmp_arch = archive_area(str(path), mtime, drop_low, veg_only, viirs_key, seasonal_on, int(min_monthly), aoi_wkt, int(calib_year))
            comp = _cmp_arch[(_cmp_arch["acq_date"] >= pd.Timestamp(d0p)) & (_cmp_arch["acq_date"] <= pd.Timestamp(d1p))]
            if comp.empty:
                st.info("No detections in the same dates of the previous year for this area.")
            else:
                w_sub, w_cmp = S["w_sum"], float(comp["weight"].sum())
                pct = (w_sub - w_cmp) / w_cmp * 100 if w_cmp > 0 else np.nan
                m1, m2 = st.columns(2)
                m1.metric(
                    "Selected period",
                    f"{fmt(w_sub)}",
                    help="VIIRS-equivalent detections in the selected window.",
                )
                m2.metric(
                    "Previous year, same dates",
                    f"{fmt(w_cmp)}",
                    delta=(f"{pct:+.0f}%" if np.isfinite(pct) else None),
                    delta_color="inverse",
                    help="Same calendar dates one year earlier, same area and filters.",
                )
                comp_mon = comp.groupby("month")["weight"].sum()
                mon = pd.DataFrame({
                    "month": range(1, 13),
                    "Selected": [float(by_month_sel.get(mo, 0.0)) for mo in range(1, 13)],
                    "Previous year": [float(comp_mon.get(mo, 0.0)) for mo in range(1, 13)],
                })
                cfig = go.Figure()
                for col, nm, clr in (("Selected", "Selected period", VIIRS_COLOR), ("Previous year", "Previous year", "rgba(203,197,185,0.75)")):
                    cfig.add_bar(x=[calendar.month_abbr[m] for m in mon["month"]], y=mon[col], name=nm, marker_color=clr)
                cfig.update_layout(barmode="group")
                show(tidy(cfig, "Monthly detections: selected period vs same dates last year", 320), "cmp_year")
                st.caption(
                    "Both windows use the same area and filters. Months outside the selected "
                    "range are simply absent from the selected series."
                )
        elif cmp_mode == "Median year, same months":
            months_in = sorted(int(m) for m in pivot_cov.columns[pivot_cov.notna().any()])
            med = med_by_month.reindex(months_in)
            cfig = go.Figure()
            cfig.add_bar(
                x=[calendar.month_abbr[m] for m in months_in],
                y=[float(by_month_sel.get(m, 0.0)) for m in months_in],
                name="Selected period",
                marker_color=VIIRS_COLOR,
            )
            cfig.add_scatter(
                x=[calendar.month_abbr[m] for m in months_in],
                y=med.to_numpy(float),
                mode="lines+markers",
                name="Median of complete years",
                line=dict(color=SAGE_COLOR, width=2, dash="dash"),
            )
            show(tidy(cfig, "Selected period vs a median year, by calendar month", 320), "cmp_med")
            st.caption(
                "The dashed line is the median of the complete years inside the selected range "
                "for each calendar month — a 'typical year' benchmark, not a single past year."
            )

        if has_frp and S["frp_sum"] > 0:
            fr = S["monthly_agg"].groupby("year")["frp_mw"].sum()
            ffig = go.Figure(
                go.Scatter(
                    x=fr.index,
                    y=fr.to_numpy(),
                    mode="lines+markers",
                    line=dict(color="#f06428", width=2),
                    fill="tozeroy",
                    fillcolor="rgba(240,100,40,0.14)",
                    name="FRP",
                )
            )
            show(tidy(ffig, "Annual fire radiative power (FRP)", 300), "frp_year")
            st.caption(
                "FRP is satellite-measured fire intensity in megawatts, summed per year and "
                "averaged across the active constellation. It is an intensity proxy — not a "
                "burned-area measurement — and can be dominated by a few large fires or "
                "persistent industrial heat sources."
            )

        # Cumulative year-over-year burn pacing
        if len(full_years) >= 3:
            daily = cumulative_daily(skey, tuple(years))
            month_starts = [pd.Timestamp(2021, m, 1).dayofyear for m in range(1, 13)]
            month_labels = [calendar.month_abbr[m] for m in range(1, 13)]

            spot_opts = sorted([int(y) for y in daily.index], reverse=True)
            spot_year = st.selectbox(
                "Spotlight year on cumulative curve",
                spot_opts,
                index=0,
                key=f"cum_spot_{match}_{aoi_key}",
            )

            cfig = go.Figure()
            for y in full_years:
                if y == spot_year:
                    continue
                cfig.add_trace(
                    go.Scatter(
                        x=list(range(1, 366)),
                        y=daily.loc[y].to_numpy(),
                        mode="lines",
                        line=dict(color="rgba(203,197,185,0.16)", width=1),
                        name=str(y),
                        showlegend=False,
                        hovertemplate=f"{y} · Day %{{x}}: %{{y:,.0f}}<extra></extra>",
                    )
                )

            med_cum = daily.loc[full_years].median()
            cfig.add_trace(
                go.Scatter(
                    x=list(range(1, 366)),
                    y=med_cum.to_numpy(),
                    mode="lines",
                    line=dict(color=SAGE_COLOR, width=2, dash="dash"),
                    name="Median year",
                )
            )

            spot_vals = daily.loc[spot_year].to_numpy()
            if spot_year == ly and ly not in full_years:
                cutoff = min(int(latest.dayofyear), 365)
                xs_spot = list(range(1, cutoff + 1))
                ys_spot = spot_vals[:cutoff]
            else:
                xs_spot = list(range(1, 366))
                ys_spot = spot_vals

            cfig.add_trace(
                go.Scatter(
                    x=xs_spot,
                    y=ys_spot,
                    mode="lines",
                    line=dict(color=VIIRS_COLOR, width=3),
                    name=str(spot_year),
                )
            )
            if len(xs_spot):
                cfig.add_trace(
                    go.Scatter(
                        x=[xs_spot[-1]],
                        y=[ys_spot[-1]],
                        mode="markers",
                        marker=dict(color=VIIRS_COLOR, size=8, line=dict(color="#121212", width=1.5)),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
            cfig.update_xaxes(tickmode="array", tickvals=month_starts, ticktext=month_labels)
            show(tidy(cfig, f"Cumulative burn pacing: {spot_year} against all complete years", 360), "cumpace")

        if status is not None:
            vals = pd.concat([hist, pd.Series({ly: current})])
            bar = go.Figure(
                go.Bar(
                    x=vals.index,
                    y=vals.to_numpy(),
                    marker_color=["rgba(146,141,130,0.48)"] * len(hist) + [VIIRS_COLOR],
                    showlegend=False,
                )
            )
            bar.add_scatter(
                x=[vals.index.min(), vals.index.max()],
                y=[status["median"]] * 2,
                mode="lines",
                name="Median of past years",
                line=dict(color=SAGE_COLOR, dash="dash", width=2),
            )
            bar.update_xaxes(dtick=2)
            show(tidy(bar, f"{calendar.month_name[lm]}, days 1–{last_day}, every year"), "monthcmp")

    elif _sel == "Timelapse":
        try:
            if aoi_poly is not None:
                bx0, by0, bx1, by1 = aoi_poly.bounds
                lat_lo, lat_hi, lon_lo, lon_hi = by0, by1, bx0, bx1
            elif bbox:
                lat_lo, lat_hi, lon_lo, lon_hi = bbox
            else:
                lat_lo, lat_hi = float(sub["latitude"].min()), float(sub["latitude"].max())
                lon_lo, lon_hi = float(sub["longitude"].min()), float(sub["longitude"].max())
            span = max(lon_hi - lon_lo, (lat_hi - lat_lo) * 1.6, 0.05)
            zoom_t = float(np.clip(np.log2(773 / span) - 0.3, 1, 11))

            tl, cell_t = timelapse_grid(skey)
            cap = max(float(tl["w"].quantile(0.99)), 1.0)

            tl_view = st.radio(
                "Timelapse view", ["Map", "Simple (no map tiles)"], horizontal=True,
                key=f"tl_view_{match}",
                help="Simple draws the cells on a plain dark canvas with the country outline. "
                     "Use it if the base-map tiles do not load on your connection.",
            )

            # country outline (shared by both views)
            lon_l, lat_l = [], []
            if match in geoms_wkb:
                try:
                    g_out = shapely.from_wkb(geoms_wkb[match]).simplify(0.02, preserve_topology=True)
                    for pg in (list(g_out.geoms) if hasattr(g_out, "geoms") else [g_out]):
                        if hasattr(pg, "exterior") and not pg.is_empty:
                            xs_, ys_ = pg.exterior.xy
                            lon_l += list(xs_) + [None]
                            lat_l += list(ys_) + [None]
                except Exception:
                    lon_l, lat_l = [], []

            if tl_view == "Map":
                tile_style = style if TILES.get(style) else "Dark"
                layer_def = dict(
                    below="traces",
                    sourcetype="raster",
                    source=[TILES[tile_style]["tiles"]],
                    sourceattribution=TILES[tile_style]["attr"],
                )
                args = dict(
                    lat="lat", lon="lon", z="w", radius=14, animation_frame="year",
                    center=dict(lat=(lat_lo + lat_hi) / 2, lon=(lon_lo + lon_hi) / 2),
                    zoom=zoom_t, color_continuous_scale="YlOrRd", range_color=(0, cap), opacity=0.85,
                )
                # Solid background so detections stay visible when tiles do not load
                bg_col = "#e6e6e6" if style == "Light" else "#121212"
                bg_layer = dict(
                    below="traces", sourcetype="geojson", type="fill", color=bg_col, opacity=1.0,
                    source={"type": "Feature", "properties": {}, "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[-180, -85], [180, -85], [180, 85], [-180, 85], [-180, -85]]],
                    }},
                )
                layers = [bg_layer] + ([layer_def] if TILES.get(style) else [])
                new_api = hasattr(px, "density_map")
                if new_api:
                    fig_t = px.density_map(tl, map_style="white-bg", **args)
                    fig_t.update_layout(map_layers=layers)
                else:
                    fig_t = px.density_mapbox(tl, mapbox_style="white-bg", **args)
                    fig_t.update_layout(mapbox_layers=layers)
                if lon_l:
                    Scatter = go.Scattermap if new_api else go.Scattermapbox
                    fig_t.add_trace(Scatter(
                        lon=lon_l, lat=lat_l, mode="lines", hoverinfo="skip", showlegend=False,
                        line=dict(color="rgba(184,184,184,0.55)", width=1),
                    ))
                fig_t.update_layout(
                    height=640, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(family=FONT_PLOT, color="#b8b8b8"),
                    coloraxis_colorbar=dict(title="Detections / cell", thickness=12, tickfont=dict(color="#8f8f8f")),
                )
            else:
                dlon = max(lon_hi - lon_lo, 0.05)
                px_cell = float(np.clip(cell_t / dlon * 900, 3, 18))
                tl2 = tl.assign(sz=1.0, sym="cell")
                fig_t = px.scatter(
                    tl2, x="lon", y="lat", color="w", animation_frame="year",
                    size="sz", size_max=px_cell, symbol="sym", symbol_sequence=["square"],
                    color_continuous_scale="YlOrRd", range_color=(0, cap), opacity=0.9,
                    labels=dict(w="Detections / cell"),
                )
                pad_x, pad_y = dlon * 0.04, max(lat_hi - lat_lo, 0.05) * 0.04
                fig_t.update_xaxes(range=[lon_lo - pad_x, lon_hi + pad_x], visible=False)
                fig_t.update_yaxes(
                    range=[lat_lo - pad_y, lat_hi + pad_y], visible=False,
                    scaleanchor="x", scaleratio=1.0 / max(np.cos(np.radians((lat_lo + lat_hi) / 2)), 0.1),
                )
                if lon_l:
                    fig_t.add_trace(go.Scatter(
                        x=lon_l, y=lat_l, mode="lines", hoverinfo="skip", showlegend=False,
                        line=dict(color="rgba(184,184,184,0.55)", width=1),
                    ))
                fig_t.update_layout(
                    height=640, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#121212",
                    font=dict(family=FONT_PLOT, color="#b8b8b8"),
                    coloraxis_colorbar=dict(title="Detections / cell", thickness=12, tickfont=dict(color="#8f8f8f")),
                )
            st.caption(
                "Press play to watch the burning season by season. Each frame is one year of "
                f"VIIRS-equivalent detections on a grid of about {cell_t:g}\u00b0. "
                "The colour scale is locked across every frame so years can be compared directly."
            )
            show(fig_t, f"timelapse-{match}-{aoi_key}-{tl_view[:3]}")
        except Exception as exc:
            st.info(f"The timelapse could not be drawn here ({exc}). Update plotly to 5.24 or newer and try again.")

    elif _sel == "Compare":
        render_compare()

    elif _sel == "Forecast":
        render_forecast(
            sub,
            match,
            bbox,
            aoi_poly,
            region_text,
            skey,
            style,
        )

    elif _sel == "Fire Events":
        render_fire_events(skey)

    elif _sel == "Hotspot Persistence":
        render_persistence(skey)

    elif _sel == "Season Timing":
        render_season_timing(skey)

    elif _sel == "Intensity (FRP)":
        render_intensity(skey)

    elif _sel == "Carbon & Smoke":
        render_carbon_smoke(skey)

    elif _sel == "Forecast Scorecard":
        render_scorecard(skey)

    elif _sel == "Early Warning Center":
        st.markdown(
            '<p class="lede">A historical anomaly monitor for the selected region. '
            'It highlights dates when harmonized hotspot activity was unusually high '
            'relative to the same day of year in other complete years.</p>',
            unsafe_allow_html=True,
        )
        st.caption(
            "These are archive-based anomaly signals, not live emergency alerts or confirmed fire perimeters. "
            "They follow the selected area's quality filters and AOI; the daily archive scan is not limited "
            "to the date slider. Check current local conditions before operational decisions."
        )

        w1, w2, w3 = st.columns(3)
        if status is not None:
            w1.metric("Latest month vs history", status["label"].title())
            w2.metric("Latest-month rank", f"{ordinal(status['rank'])} of {status['n']}")
            w3.metric("Latest-month detections", fmt(current))
        else:
            w1.metric("Latest observation", f"{S['latest']:%d %b %Y}")
            w2.metric("Historical comparison", "Not available")
            w3.metric("Detections in selected month", fmt(current))

        if status is not None:
            st.caption(
                f"The latest {calendar.month_name[lm]} period through day {last_day} has "
                f"{current:,.0f} VIIRS-equivalent detections versus a historical median of "
                f"{status['median']:,.0f} for the same days. This comparison is descriptive, "
                "not a prediction of spread or severity."
            )

        if alert_days is None or alert_days.empty:
            st.info(
                "No daily anomaly candidates met the archive rule (at least 10 detections and "
                "at least 2× the median for that day of year), or there are too few complete "
                "years to calculate the comparison."
            )
        else:
            alert_view = alert_days.copy()
            alert_view["_ratio"] = pd.to_numeric(
                alert_view["Times usual"].astype(str).str.replace("×", "", regex=False),
                errors="coerce",
            )
            peak = alert_view.loc[alert_view["_ratio"].idxmax()]
            e1, e2, e3 = st.columns(3)
            e1.metric("Anomaly days shown", f"{len(alert_view):,}")
            e2.metric("Largest anomaly", f"{peak['_ratio']:.1f}× usual")
            e3.metric("Largest day", str(peak["Date"]))

            chart_alerts = alert_view.sort_values("_ratio", ascending=True)
            fig_alert = px.bar(
                chart_alerts, x="_ratio", y="Date", orientation="h",
                hover_data={"Detections": True, "Usual for that day": True, "_ratio": ":.1f"},
                labels={"_ratio": "Times historical median", "Date": "Date"},
                color="_ratio", color_continuous_scale="YlOrRd",
            )
            fig_alert.update_layout(height=max(300, 34 * len(chart_alerts)), showlegend=False)
            show(tidy(fig_alert, "Largest historical daily anomalies", max(320, 34 * len(chart_alerts))), "early-warning-anomalies")
            st.dataframe(alert_days, hide_index=True, use_container_width=True)
            st.caption(
                "The archive rule compares each candidate date with the median activity on the same "
                "day of year across other complete years. A spike can reflect a real event, sensor "
                "sampling differences, or persistent thermal sources; it requires human review."
            )

    elif _sel == "Critical Periods Explorer":
        st.markdown(
            '<p class="lede">Find the months when this region historically records the most '
            'satellite-detected fire activity, using complete monthly observations rather than '
            'partially covered months.</p>',
            unsafe_allow_html=True,
        )
        pivot_periods = S["pivot_full"]
        period_rows = []
        for mo in range(1, 13):
            vals = pivot_periods[mo].dropna().astype(float)
            period_rows.append({
                "month": mo,
                "month_name": calendar.month_abbr[mo],
                "median": float(vals.median()) if len(vals) else np.nan,
                "q25": float(vals.quantile(0.25)) if len(vals) else np.nan,
                "q75": float(vals.quantile(0.75)) if len(vals) else np.nan,
                "years": int(vals.size),
            })
        period_stats = pd.DataFrame(period_rows).dropna(subset=["median"])
        if period_stats.empty:
            st.info("There are not enough complete monthly observations in this date range to establish critical periods.")
        else:
            top_month = period_stats.loc[period_stats["median"].idxmax()]
            monthly_values = period_stats.set_index("month")["median"].reindex(range(1, 13)).to_numpy(float)
            three_month_windows = []
            for start_idx in range(12):
                idx = [(start_idx + offset) % 12 for offset in range(3)]
                vals = monthly_values[idx]
                if np.isfinite(vals).all():
                    three_month_windows.append((float(vals.sum()), idx))
            strongest_window = max(three_month_windows, key=lambda item: item[0]) if three_month_windows else None

            p1, p2, p3 = st.columns(3)
            p1.metric("Historically busiest month", calendar.month_name[int(top_month["month"])])
            p2.metric("Median detections in peak month", fmt(top_month["median"]))
            p3.metric("Peak-month observations", f"{int(top_month['years'])} complete months")
            if strongest_window:
                mnames = [calendar.month_abbr[idx + 1] for idx in strongest_window[1]]
                st.markdown(
                    f"**Strongest three-month window:** {' – '.join(mnames)} "
                    f"(combined monthly climatology: {fmt(strongest_window[0])} detections)."
                )

            err_plus = (period_stats["q75"] - period_stats["median"]).clip(lower=0)
            err_minus = (period_stats["median"] - period_stats["q25"]).clip(lower=0)
            fig_period = go.Figure(go.Bar(
                x=period_stats["month_name"], y=period_stats["median"],
                marker_color=DAY_COLOR,
                error_y=dict(type="data", symmetric=False,
                             array=err_plus, arrayminus=err_minus, thickness=1.2, width=3),
                customdata=period_stats[["years", "q25", "q75"]].to_numpy(),
                hovertemplate=("%{x}<br>Median: %{y:,.0f}<br>"
                               "25th–75th percentile: %{customdata[1]:,.0f}–%{customdata[2]:,.0f}<br>"
                               "Complete month-years: %{customdata[0]}<extra></extra>"),
            ))
            fig_period.update_yaxes(title="VIIRS-equivalent detections / month")
            show(tidy(fig_period, "Historical monthly fire-activity climatology", 390), "critical-period-monthly")

            heat = pivot_periods.copy()
            heat = heat.loc[heat.notna().any(axis=1)]
            if not heat.empty:
                zvals = heat.to_numpy(dtype=float)
                positives = zvals[np.isfinite(zvals) & (zvals > 0)]
                vmax = float(np.percentile(positives, 98)) if positives.size else 1.0
                fig_heat = go.Figure(go.Heatmap(
                    z=zvals, x=[calendar.month_abbr[m] for m in range(1, 13)],
                    y=[str(int(y)) for y in heat.index], colorscale="YlOrRd",
                    zmin=0, zmax=max(vmax, 1.0),
                    hovertemplate="Year %{y}<br>%{x}: %{z:,.0f} detections<extra></extra>",
                    colorbar=dict(title="Detections"),
                ))
                fig_heat.update_layout(height=max(300, min(620, 26 * len(heat) + 100)))
                show(tidy(fig_heat, "Seasonality by year (blank cells are incomplete months)", max(300, min(620, 26 * len(heat) + 100))), "critical-period-heatmap")
            st.caption(
                "The monthly bars show the median of fully observed months in the selected record; "
                "whiskers show the 25th–75th percentile. The heatmap preserves year-to-year variation. "
                "Hotspot detections are not burned area, fire perimeters, or emissions."
            )

    elif _sel == "Sensor Reliability":
        st.markdown(
            '<p class="lede">Inspect the evidence behind the MODIS–VIIRS splice: sensor coverage, '
            'overlap calibration, uncertainty, and the quality fields present in the source archive.</p>',
            unsafe_allow_html=True,
        )
        flags = info.get("flags", {})
        raw_n = max(int(flags.get("n_raw", 0)), 1)
        low_n = int(flags.get("n_lowconf_total", 0))
        nonveg_n = int(flags.get("n_nonveg_total", 0))
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Deduplicated records", fmt(flags.get("n_raw", 0)))
        q2.metric("Low-confidence records", f"{low_n / raw_n * 100:.1f}%" if flags.get("has_conf") else "n/a",
                  help=f"{low_n:,} of {raw_n:,} records flagged low confidence; n/a means the source has no confidence field.")
        q3.metric("Non-vegetation records", f"{nonveg_n / raw_n * 100:.1f}%" if flags.get("has_type") else "n/a",
                  help=f"{nonveg_n:,} of {raw_n:,} records classified as non-vegetation thermal sources; n/a means the source has no FIRMS type field.")
        q4.metric("Local-time coverage", "Available" if flags.get("has_time") else "Unavailable")

        if info.get("has_both"):
            ci = info.get("factor_ci")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("VIIRS / MODIS factor", f"×{info['factor']:.2f}", delta=f"95% range {ci[0]:.2f}–{ci[1]:.2f}" if ci else None, delta_color="off")
            r2.metric("Overlap months", f"{info['n_valid']:,}")
            r3.metric("Monthly correlation", "n/a" if pd.isna(info["corr"]) else f"{info['corr']:.2f}")
            r4.metric("Leave-one-year-out error", "n/a" if pd.isna(info["err_loyo"]) else f"{info['err_loyo'] * 100:.1f}%")
            st.caption(
                "Calibration is estimated from the MODIS/VIIRS overlap in the whole country archive, "
                "not independently fitted to each drawn area. Treat AOI-level scaled values as approximate."
            )
            overlap = info.get("overlap", pd.DataFrame())
            if not overlap.empty and {"MODIS", "VIIRS", "valid", "ym"}.issubset(overlap.columns):
                ov = overlap[overlap["valid"]].copy()
                if not ov.empty:
                    fig_overlap = go.Figure(go.Scatter(
                        x=ov["MODIS"], y=ov["VIIRS"], mode="markers",
                        marker=dict(color=VIIRS_COLOR, size=8, opacity=0.8),
                        text=ov["ym"].dt.strftime("%b %Y"),
                        hovertemplate="%{text}<br>MODIS %{x:,.0f}<br>VIIRS %{y:,.0f}<extra></extra>",
                        name="Overlap month",
                    ))
                    xmax = float(ov["MODIS"].max())
                    fig_overlap.add_scatter(
                        x=[0, xmax], y=[0, xmax * float(info["factor"])],
                        mode="lines", name=f"Fitted factor ×{info['factor']:.2f}",
                        line=dict(color=SAGE_COLOR, dash="dash"),
                    )
                    fig_overlap.update_xaxes(title="MODIS monthly detections")
                    fig_overlap.update_yaxes(title="VIIRS monthly detections")
                    show(tidy(fig_overlap, "MODIS–VIIRS overlap used for harmonization", 380), "sensor-overlap-quality")
        else:
            st.info("Only one sensor family is present in this archive, so a MODIS–VIIRS overlap calibration cannot be estimated.")

        raw_monthly = info.get("raw_monthly", pd.DataFrame())
        if not raw_monthly.empty:
            sensor_monthly = (
                raw_monthly.groupby(["ym", "sensor"], observed=True)["n"]
                .sum().reset_index()
            )
            fig_coverage = px.line(
                sensor_monthly, x="ym", y="n", color="sensor",
                labels={"ym": "Month", "n": "Raw detections", "sensor": "Sensor"},
                color_discrete_map=SENSOR_COLORS,
            )
            show(tidy(fig_coverage, "Raw monthly coverage by sensor (before harmonized weighting)", 360), "sensor-coverage-quality")
            platform_totals = (
                raw_monthly.groupby("platform", observed=True)["n"].sum()
                .sort_values(ascending=True).tail(8).reset_index()
            )
            if not platform_totals.empty:
                fig_platform = px.bar(
                    platform_totals, x="n", y="platform", orientation="h",
                    labels={"n": "Raw detections", "platform": "Satellite platform"},
                )
                show(tidy(fig_platform, "Archive coverage by satellite platform", 300), "sensor-platform-quality")

        quality_rows = [
            {"Quality field": "Confidence", "Available": bool(flags.get("has_conf")), "Interpretation": "Supports filtering lower-confidence detections"},
            {"Quality field": "FIRMS fire type", "Available": bool(flags.get("has_type")), "Interpretation": "Helps distinguish vegetation from other thermal sources"},
            {"Quality field": "Satellite/platform", "Available": bool(flags.get("has_platform")), "Interpretation": "Supports active-constellation normalization"},
            {"Quality field": "Acquisition time", "Available": bool(flags.get("has_time")), "Interpretation": "Supports approximate local-solar-time diagnostics"},
            {"Quality field": "FRP", "Available": bool(flags.get("has_frp")), "Interpretation": "Fire radiative power; an intensity proxy, not burned area"},
        ]
        st.dataframe(pd.DataFrame(quality_rows), hide_index=True, use_container_width=True)
        with st.expander("How to interpret reliability metrics"):
            st.markdown(
                "- The calibration factor is a statistical bridge between sensor detection rates, not a correction to burned area.\n"
                "- A high correlation does not by itself prove that both sensors detect every fire equally.\n"
                "- Leave-one-year-out error is a simple out-of-sample check on the overlap fit.\n"
                "- Missing quality fields limit which filters and diagnostics can be applied.\n"
                "- Sensor coverage steps can reflect satellites joining the constellation, not a real change in fire activity."
            )

    elif _sel == "Response Briefing":
        st.markdown(
            '<p class="lede">Create a concise, evidence-based briefing for the selected region and '
            'analysis period. It summarizes historical anomalies, seasonal timing, sensor calibration, '
            'and key limitations for a human decision-maker.</p>',
            unsafe_allow_html=True,
        )
        area_label = f"Custom area (~{aoi_area:,.0f} km²)" if aoi_area is not None else "Whole region"
        lines = [
            f"# The Burn Record — Response Briefing",
            f"## {region_text}",
            "",
            f"- Analysis period: {d0} to {d1}",
            f"- Geographic scope: {area_label}",
            f"- Latest observation in selected data: {S['latest']:%d %B %Y}",
            f"- Harmonized detections: {S['w_sum']:,.0f} VIIRS-equivalent detections from {S['n_rows']:,} records",
            f"- Sensors present: {', '.join(S['sensors_present']) or 'not identified'}",
        ]
        if S.get("status") is not None:
            lines += [
                "", "## Current activity versus history",
                f"- Latest {calendar.month_name[lm]} period through day {last_day}: {current:,.0f} detections.",
                f"- Historical median for the same days: {status['median']:,.0f} detections.",
                f"- Relative standing: {status['label']} ({ordinal(status['rank'])} highest of {status['n']}).",
            ]
        if S.get("alert_days") is not None and len(S["alert_days"]):
            lines += ["", "## Largest historical daily anomalies"]
            for row in S["alert_days"].head(5).itertuples(index=False):
                lines.append(
                    f"- {row[0]}: {int(row[1]):,} detections versus {int(row[2]):,} usual ({row[3]})."
                )
        med = S["med_by_month"].dropna()
        if len(med):
            peak_mo = int(med.idxmax())
            lines += [
                "", "## Seasonal context",
                f"- Historically busiest month in the selected record: {calendar.month_name[peak_mo]}.",
                f"- Median monthly activity in that month: {float(med.loc[peak_mo]):,.0f} detections.",
                f"- Months with complete observations available: {len(med)} of 12.",
            ]
        if info.get("has_both"):
            ci = info.get("factor_ci")
            ci_txt = f"; bootstrap 95% interval {ci[0]:.2f}–{ci[1]:.2f}" if ci else ""
            lines += [
                "", "## Sensor harmonization",
                f"- VIIRS/MODIS calibration factor: {info['factor']:.2f}{ci_txt}.",
                f"- Valid overlap months: {info['n_valid']}; monthly correlation: {info['corr']:.2f}.",
                f"- Leave-one-year-out error: {info['err_loyo'] * 100:.1f}%" if not pd.isna(info["err_loyo"]) else "- Leave-one-year-out error: unavailable.",
            ]
        if S.get("trend_h") is not None:
            lines += ["", "## Long-term trend", f"- Annual trend across {len(S['full_years'])} complete years: {S['trend_h'][0]:+.1f}% per year (Theil–Sen estimate)."]
        _br_fuel = st.session_state.get("carbon_fuel_preset", "Savanna & Grassland")
        _br_dur = float(st.session_state.get("carbon_duration_h", 1.0))
        _br_cr_lbl = st.session_state.get("carbon_cr_mode", "Wooster et al. (0.368 kg/MJ)")
        _br_cr = CARBON_CR_OPTIONS.get(_br_cr_lbl, WOOSTER_CR)
        _br_carbon = compute_carbon_smoke(skey, _br_fuel, _br_dur, _br_cr) if has_frp else None
        if _br_carbon is not None:
            lines += [
                "", "## Carbon & smoke estimate (FRE-based)",
                f"- Fuel preset: {_br_carbon['fuel_preset']} (overpass window {_br_carbon['duration_h']:.2g} h; CR {_br_carbon['cr_kg_mj']:.3f} kg/MJ).",
                f"- Estimated CO₂: {_fmt_mass_t(_br_carbon['co2_t'])} (uncertainty range {_fmt_mass_t(_br_carbon['co2_lo_t'])} – {_fmt_mass_t(_br_carbon['co2_hi_t'])}).",
                f"- Estimated PM2.5 smoke: {_fmt_mass_t(_br_carbon['pm25_t'])} (uncertainty range {_fmt_mass_t(_br_carbon['pm25_lo_t'])} – {_fmt_mass_t(_br_carbon['pm25_hi_t'])}).",
                f"- Dry biomass burned: {_fmt_mass_t(_br_carbon['dm_kt'] * 1e3)}; equivalent to ~{_br_carbon['cars_eq']:,.0f} passenger cars/year.",
            ]
        if S.get("field_notes"):
            lines += ["", "## Interpretation notes"]
            for note in S["field_notes"]:
                lines.append(f"- {note['tag']}: {note['head']}. {note['body']}")
        lines += [
            "", "## Important limitations",
            "- Hotspot detections are satellite observations, not fire perimeters or burned area.",
            "- FRE-based carbon and PM2.5 values carry a ±35% structural uncertainty envelope and depend on fuel-type assumptions.",
            "- Historical anomaly days require review; they are not live alerts or confirmed incidents.",
            "- Satellite overpass times, sensor changes, cloud cover, and archive completeness affect observations.",
            "- The MODIS–VIIRS calibration is fitted to the whole country archive; custom-area values are approximate.",
            "", "Source: NASA FIRMS active-fire detections (MODIS Terra/Aqua and VIIRS SNPP/NOAA-20/NOAA-21).",
            "Generated by The Burn Record for the NASA Space Apps Challenge 2026 project.",
        ]
        briefing_text = "\n".join(lines)
        sitrep_html = build_situation_report_html(
            region_text=region_text, d0=d0, d1=d1, aoi_area=aoi_area,
            S=S, info=info, carbon_res=_br_carbon,
        )
        st.success("Briefing and printable A4 situation report prepared from the current cached analysis.")
        d_html, d_pdf, d_md = st.columns(3)
        d_html.download_button(
            "Download printable report (HTML → PDF)",
            data=sitrep_html.encode("utf-8"),
            file_name=f"{slug(match, canon)}_situation_report.html",
            mime="text/html",
            use_container_width=True,
        )
        _active_lang = _current_language()
        if _active_lang in ("ar", "zh-CN", "hi"):
            d_pdf.info(
                "For crisp Arabic (RTL), Chinese, or Hindi PDF output, download the Printable Report (HTML → PDF) and use Print → Save as PDF."
            )
        else:
            try:
                _pdf_text = briefing_text
                _pdf_title = f"The Burn Record — {region_text}"
                if _active_lang != "en":
                    _pdf_text = "\n".join(_translate_markdown_lines(lines, _active_lang))
                    _pdf_title = _translate_text(_pdf_title)
                pdf_data = build_briefing_pdf(_pdf_text, _pdf_title)
                d_pdf.download_button(
                    "Download PDF briefing", data=pdf_data,
                    file_name=f"{slug(match, canon)}_response_briefing.pdf",
                    mime="application/pdf", use_container_width=True,
                )
            except ImportError:
                d_pdf.info("Direct PDF export needs ReportLab (`pip install reportlab`). Use Printable Report (HTML → PDF) instead.")
            except Exception as exc:
                d_pdf.warning(f"PDF export was unavailable ({exc}). The printable HTML and Markdown briefings are ready.")
        _md_out = briefing_text if _active_lang == "en" else "\n".join(_translate_markdown_lines(lines, _active_lang))
        d_md.download_button(
            "Download Markdown briefing", data=_md_out.encode("utf-8"),
            file_name=f"{slug(match, canon)}_response_briefing.md",
            mime="text/markdown", use_container_width=True,
        )
        with st.expander("Preview briefing", expanded=True):
            st.markdown(briefing_text)

    elif _sel == "Recent activity & sources":
        with st.spinner("Analysing recent activity and fire sources\u2026"):
            render_predict(sub, style, match, bbox, aoi_poly, region_text, skey)

    elif _sel == "Harmonization":
        if not info["has_both"]:
            st.info(
                "This file has one sensor only, so no MODIS/VIIRS harmonization is needed. "
                "Detections are still normalized per satellite."
            )
        else:
            split = info["split"]
            st.markdown(
                f'<div class="method-list">'
                f'<div class="method-item"><b>1. Filter</b>'
                f"<p>Low-confidence and non-vegetation detections are removed per your sidebar settings.</p></div>"
                f'<div class="method-item"><b>2. Per-satellite weight</b>'
                f"<p>Each detection is divided by the active satellite count of its sensor on that date.</p></div>"
                f'<div class="method-item"><b>3. Cross-calibration</b>'
                f'<p>From {split:%B %Y}, overlapping months up to {calib_year} give a median VIIRS / MODIS ratio of ×{info["factor"]:.2f} across the full file; later months are excluded to limit orbit-drift bias.</p></div>'
                f'<div class="method-item"><b>4. Splice</b>'
                f"<p>Scaled MODIS covers the record before {split:%B %Y}; VIIRS covers {split:%B %Y} onward without double-counting.</p></div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            ci = info["factor_ci"]
            h1, h2, h3, h4 = st.columns(4)
            h1.metric(
                "Scaling factor",
                f"×{info['factor']:.2f}",
                delta=f"range {ci[0]:.2f}–{ci[1]:.2f}" if ci else None,
                delta_color="off",
                help="Bootstrap 95% range over the overlap months.",
            )
            h2.metric("Overlap months used", info["n_valid"])
            h3.metric(
                "Monthly correlation",
                "n/a" if np.isnan(info["corr"]) else f"{info['corr']:.2f}",
                help="Pearson r between MODIS and VIIRS monthly counts in the overlap.",
            )
            err = info["err_seasonal"] if scaling.startswith("By") else info["err_single"]
            h4.metric(
                "Median monthly error",
                "n/a" if np.isnan(err) else f"{err * 100:.0f}%",
                help="How far scaled MODIS lands from VIIRS in the overlap months.",
            )

            v1, v2 = st.columns(2)
            v1.metric(
                "Out-of-sample error",
                "n/a" if np.isnan(info["err_loyo"]) else f"{info['err_loyo'] * 100:.0f}%",
                help="Leave-one-year-out: the factor is fitted on the other overlap years and "
                "used to predict each held-out year's VIIRS monthly counts.",
            )
            if trend_raw is not None and trend_h is not None:
                v2.metric(
                    "Trend without vs with scaling",
                    f"{trend_raw[0]:+.1f}% vs {trend_h[0]:+.1f}% / yr",
                    help="Same area and years. Without scaling, the jump from MODIS to VIIRS "
                    "shows up as a fake trend in the record.",
                )
            else:
                v2.metric(
                    "Trend without vs with scaling",
                    "n/a",
                    help="Needs at least five complete years in the selected range.",
                )

            ov = info["overlap"]
            ovv = ov[ov["valid"]] if len(ov) else ov
            if len(ovv):
                sc = go.Figure()
                sc.add_trace(
                    go.Scatter(
                        x=ovv["MODIS"],
                        y=ovv["VIIRS"],
                        mode="markers",
                        marker=dict(color=VIIRS_COLOR, size=7, opacity=0.82),
                        name="Overlap month",
                        text=ovv["ym"].dt.strftime("%b %Y"),
                        hovertemplate="%{text}<br>MODIS %{x:.0f}<br>VIIRS %{y:.0f}<extra></extra>",
                    )
                )
                xmax = float(ovv["MODIS"].max())
                sc.add_trace(
                    go.Scatter(
                        x=[0, xmax],
                        y=[0, xmax * info["factor"]],
                        mode="lines",
                        line=dict(color=SAGE_COLOR, dash="dash", width=2),
                        name=f"VIIRS = {info['factor']:.2f} × MODIS",
                    )
                )
                sc.update_xaxes(title="MODIS monthly detections (per-satellite)")
                sc.update_yaxes(title="VIIRS monthly detections")
                show(tidy(sc, "Overlap months (whole file): MODIS against VIIRS", 360), "overlap")

            rm = info["raw_monthly"]
            rm = rm[(rm["ym"] >= pd.Timestamp(d0).to_period("M").start_time) & (rm["ym"] <= pd.Timestamp(d1))]
            if aoi_poly is None:
                raw_year = (
                    rm.assign(year=rm["ym"].dt.year)
                    .groupby(["year", "sensor"], observed=True)["n"]
                    .sum()
                    .unstack(fill_value=0)
                )
                cmp_ = go.Figure()
                if "MODIS" in raw_year:
                    cmp_.add_scatter(
                        x=raw_year.index,
                        y=raw_year["MODIS"],
                        mode="lines+markers",
                        name="MODIS, raw",
                        line=dict(color=MODIS_COLOR, width=1.5, dash="dot"),
                        marker=dict(size=4),
                    )
                if "VIIRS" in raw_year:
                    cmp_.add_scatter(
                        x=raw_year.index,
                        y=raw_year["VIIRS"],
                        mode="lines+markers",
                        name="VIIRS, raw (all satellites)",
                        line=dict(color=VIIRS_COLOR, width=1.5, dash="dot"),
                        marker=dict(size=4),
                    )
                cmp_.add_scatter(
                    x=annual_total.index,
                    y=annual_total.to_numpy(),
                    mode="lines+markers",
                    name="Harmonized",
                    line=dict(color="#e0e0e0", width=2.8),
                    marker=dict(size=6),
                )
                cmp_.update_xaxes(dtick=2)
                cmp_.update_yaxes(title="detections / year")
                show(tidy(cmp_, "Before and after: the raw records against the harmonized series"), "beforeafter")
            else:
                st.caption("The raw-sensor comparison is shown for the whole region. Choose Whole region to see it.")

            by_plat = rm.groupby(["ym", "platform"], observed=True)["n"].sum().unstack(fill_value=0)
            if len(by_plat):
                pf = px.line(by_plat, labels=dict(ym="", value="detections", platform="Satellite"))
                show(tidy(pf, "Raw monthly detections by satellite, whole region (before any correction)", 320), "platforms")
                st.caption(
                    "Steps in this chart happen when a satellite joins the constellation, not when fire "
                    "changes. That is why the app normalizes per satellite and defaults to SNPP only."
                )

            cont = (
                info["raw_monthly"]
                .groupby(["ym", "sensor"], observed=True)["n"]
                .sum()
                .unstack(fill_value=0)
                .sort_index()
            )
            if len(cont):
                seam = go.Figure()
                for s, nm, clr in (
                    ("MODIS", "MODIS (raw)", MODIS_COLOR),
                    ("VIIRS", "VIIRS (raw)", VIIRS_COLOR),
                    ("UNKNOWN", "Unlabelled (raw)", OTHER_COLOR),
                ):
                    if s in cont.columns and cont[s].sum() > 0:
                        seam.add_scatter(
                            x=cont.index, y=cont[s].to_numpy(), mode="lines",
                            name=nm, line=dict(color=clr, width=1.8),
                        )
                if info["split"] is not None:
                    seam.add_vline(x=info["split"], line_dash="dash", line_color="#e0e0e0")
                seam.update_xaxes(title="Month")
                seam.update_yaxes(title="Raw detections / month")
                show(tidy(seam, "Sensor continuity: raw monthly detections across the whole record", 340), "seam")
                st.caption(
                    "Raw counts before harmonization, for the whole file. The dashed line marks "
                    f"{info['split']:%B %Y}, when VIIRS becomes the primary record and scaled MODIS "
                    "is spliced out. Steps in either line are constellation changes (satellites "
                    "joining), not changes in fire activity — which is why the harmonized series "
                    "normalizes per satellite."
                )

            if scaling.startswith("By"):
                tbl = pd.DataFrame({
                    "Month": [calendar.month_abbr[mo] for mo in range(1, 13)],
                    "MODIS to VIIRS factor": [round(info["seasonal_map"][mo], 2) for mo in range(1, 13)],
                })
                with st.expander("Monthly scaling factors"):
                    st.dataframe(tbl, hide_index=True)

            if aoi_poly is not None:
                st.caption(
                    "The scaling factor is fitted on the whole region file, not this drawn area — "
                    "the true MODIS/VIIRS ratio can differ regionally, so treat scaled values here "
                    "as approximate."
                )

        with st.expander("Methods and limitations"):
            st.markdown(
                "- **Counts are detections, not area or emissions.** One fire produces many "
                "detections; FRP is an intensity proxy, not a burned-area measurement.\n"
                "- **The scaling factor is regional.** It is fitted on the whole country file, "
                "not each drawn AOI, and can differ between land-cover types.\n"
                "- **MODIS misses small fires.** Scaling matches monthly totals but cannot "
                "recover the sub-pixel detail VIIRS sees after 2012.\n"
                "- **Orbit drift is only partly handled.** Calibration can be capped at a "
                "chosen year, but Terra/Aqua overpass drift since ~2020 is not fully corrected.\n"
                "- **Recent data may be NRT.** The tail of a fresh download can be "
                "near-real-time rather than standard reprocessed quality.\n"
                "- **Source classes are conservative.** 'Industrial / static' requires a cell "
                "to recur year-round on many days; everything else stays 'unresolved' because "
                "FIRMS alone cannot separate field burning from wildfire.\n"
                "- **Sensor steps are constellation changes,** not fire changes — see the raw "
                "continuity chart above."
            )

    elif _sel == "FAQ":
        render_help_faq()

    elif _sel == "Video guide":
        render_help_video()

    elif _sel == "Contact us":
        render_help_contact()

    elif _sel == "Glossary":
        render_help_glossary()

    else:
        key = (match, str(d0), str(d1), drop_low, veg_only, viirs_mode, scaling, int(min_monthly),
               round(path.stat().st_mtime, 1), aoi_key)
        mt = S["monthly_agg"].copy()
        mt["median_same_month"] = mt["month"].map(med_by_month)
        mt["complete_month"] = [bool(full.loc[y, mo]) for y, mo in zip(mt["year"], mt["month"])]
        mt["anomaly_pct"] = np.where(
            mt["complete_month"] & (mt["median_same_month"] > 0),
            (mt["detections_viirs_equiv"] - mt["median_same_month"]) / mt["median_same_month"] * 100,
            np.nan,
        )
        mt = mt.round({"detections_viirs_equiv": 1, "median_same_month": 1, "anomaly_pct": 1, "frp_mw": 0})
        flat = (
            pivot_full.rename_axis("year")
            .reset_index()
            .melt(id_vars="year", var_name="month", value_name="n")
            .dropna()
        )

        report = [
            f"# Fire activity summary: {region_text}",
            "",
            f"- Period: {d0} to {d1} (data through {dmax})",
            f"- Area: {'whole region bounding data' if aoi_poly is None else f'custom area, about {aoi_area:,.0f} km2'}",
            f"- Detections kept: {S['n_rows']:,} (VIIRS-equivalent total {S['w_sum']:,.0f})",
            *([f"- Total FRP: {S['frp_sum']:,.0f} MW (summed per-detection fire radiative power; intensity proxy, not burned area)"]
              if has_frp and S["frp_sum"] > 0 else []),
            f"- Filters: low confidence {'dropped' if drop_low else 'kept'}, "
            f"{'vegetation fires only' if veg_only else 'all fire types'}, "
            f"VIIRS {'SNPP only' if viirs_mode.startswith('SNPP') else 'all satellites, normalized'}",
        ]
        if info["has_both"]:
            ci = info["factor_ci"]
            report += [
                f"- MODIS to VIIRS factor: {info['factor']:.2f}"
                + (f" (bootstrap range {ci[0]:.2f}-{ci[1]:.2f})" if ci else "")
                + f" from {info['n_valid']} overlap months; first full VIIRS month {info['split']:%B %Y}",
                f"- Overlap correlation r = {info['corr']:.2f}; leave-one-year-out error "
                f"{info['err_loyo'] * 100:.0f}%"
                if not np.isnan(info["corr"]) and not np.isnan(info["err_loyo"])
                else "- Overlap statistics unavailable for this file",
            ]
        if status is not None:
            report += [
                "",
                "## Current period",
                f"{calendar.month_name[lm]} 1-{last_day}, {ly}: {current:,.0f} detections against a median of "
                f"{status['median']:,.0f} for the same days in {len(hist)} earlier years "
                f"({ordinal(status['rank'])} highest of {status['n']}; {status['label']}).",
            ]
        if field_notes:
            report += ["", "## Field notes"] + [f"- **{n['tag']}** — {n['head']}: {n['body']}" for n in field_notes]
        if verdicts:
            report += ["", "## Year by year"] + [f"- {v['year']}: {v['headline']} ({v['short']})" for v in verdicts]
        if trend_h is not None:
            report += ["", f"Annual trend over {len(full_years)} complete years: {trend_h[0]:+.1f}% per year (Theil-Sen)."]
            if trend_viirs is not None:
                report += [f"VIIRS-era-only trend ({viirs_years[0]}+): {trend_viirs[0]:+.1f}% per year, independent of the MODIS scaling factor."]
        if not flat.empty:
            report += ["", "## Most active months"] + [
                f"- {calendar.month_abbr[int(r.month)]} {int(r.year)}: {r.n:,.0f}"
                for r in flat.nlargest(5, "n").itertuples()
            ]
        report += ["", "Source: NASA FIRMS active-fire detections (MODIS Terra/Aqua, VIIRS SNPP/NOAA-20/NOAA-21)."]
        report_txt = "\n".join(report)

        stem = slug(match, canon) + ("_aoi" if aoi_poly is not None else "")
        d1c, d2c, d3c = st.columns(3)
        d1c.download_button(
            "Hotspots (CSV)",
            to_csv(skey, sub),
            file_name=f"{stem}_hotspots.csv",
            mime="text/csv",
            help="The harmonized (spliced) record for the current area and period — post-2012 MODIS rows are omitted when the VIIRS-only rule applies. Includes sensor, satellite and VIIRS-equivalent weight.",
        )
        d2c.download_button(
            "Monthly series with anomalies (CSV)",
            mt.to_csv(index=False).encode(),
            file_name=f"{stem}_monthly.csv",
            mime="text/csv",
        )
        d3c.download_button(
            "Field report (Markdown)",
            report_txt.encode(),
            file_name=f"{stem}_summary.md",
            mime="text/markdown",
        )
        if aoi_poly is not None:
            st.download_button(
                "Area of interest (GeoJSON)",
                json.dumps({"type": "Feature", "properties": {}, "geometry": mapping(aoi_poly)}).encode(),
                file_name=f"{stem}.geojson",
                mime="application/geo+json",
            )
        st.dataframe(mt, hide_index=True)

else:
    if match is None:
        st.markdown(
            '<div class="masthead"><p class="lede" style="margin:.4rem 0 1rem">'
            "Pick a country on the map, or jump straight in:</p></div>",
            unsafe_allow_html=True,
        )
        _all_loaded = [k for k in regions if has_data(k) and k not in ALIASES]
        # Shuffle once per session: reshuffling every rerun moves buttons
        # between columns, which breaks Streamlit widget identity and makes
        # clicks land on the wrong (dead) button.
        if "_quick_picks" not in st.session_state:
            st.session_state["_quick_picks"] = (
                [str(k) for k in np.random.permutation(_all_loaded)[:6]]
                if _all_loaded
                else []
            )
        _quick = [k for k in st.session_state["_quick_picks"] if k in _all_loaded]
        if _quick:
            _qc = st.columns(len(_quick))
            for _i, _k in enumerate(_quick):
                if _qc[_i].button(_k.title(), key=f"quick_{_k}"):
                    st.session_state["_pending_region"] = _k
                    st.rerun()
    render_map(None, height=600)
    if match is None:
        loaded_keys = sorted(k for k in regions if has_data(k) and k not in ALIASES)
        if loaded_keys:
            st.markdown(
                '<div class="landing-caption">'
                "<span>Click any highlighted country on the map to open its archive. "
                "Inside any region, draw a polygon or enter coordinates to inspect a park, province, or watershed.</span>"
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<p class="note" style="margin-top:.85rem">Search for any country in the sidebar, and place '
                "FIRMS archive CSV or Parquet files in <code>data/</code> to light them up on the map.</p>",
                unsafe_allow_html=True,
            )

st.markdown(
    '<div class="credits">Fire detections come from NASA FIRMS (MODIS and VIIRS). Country boundaries are from '
    "Natural Earth, and base maps are from Esri and OpenStreetMap contributors. "
    "Made for the 2026 NASA Space Apps Challenge.</div>",
    unsafe_allow_html=True,
)

# Show translation problems clearly instead of silently leaving the interface in English.
if _current_language() != "en":
    _translation_problem = st.session_state.get("_burn_translation_error")
    if _translation_problem:
        _RAW_WARNING(
            "Automatic translation is not working, so some text is still shown in English. "
            "For reliable offline translation, run `python install_argos_models.py` once and restart the app. "
            f"Details: {_translation_problem}"
        )
