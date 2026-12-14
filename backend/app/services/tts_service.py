"""Text-to-Speech service using sulabhkatiyar/indic-tiny-tts-tamil (24 kHz ONNX Matcha-TTS + Vocos).

Verified ONNX architecture (sulabhkatiyar/indic-tiny-tts-tamil @ 17681b67fe591d4594a9d2da2efe116ce49575fd):
  - Pure ONNX Runtime CPU + NumPy (zero PyTorch dependency):
      * `onnx/text_encoder.onnx` (16.9 MiB) — Transformer text encoder + duration predictor
      * `onnx/flow_decoder.onnx` (18.3 MiB) — Matcha flow-matching UNet Euler ODE decoder
      * `onnx/vocoder.onnx`      (51.6 MiB) — Vocos 24,000 Hz spectral vocoder + NumPy ISTFT
  - Voices:
      * `0` -> `female` (`ta_F`, speaker id 14, calibrated length_scale 0.9596)
      * `1` -> `male`   (`ta_M`, speaker id 15, calibrated length_scale 0.9784)
  - Quality tiers (`TTS_EMOTION_ID`):
      * `0` -> Fast Real-Time (4-step Euler ODE, ~0.06x RTF — ~16x faster than real-time on CPU)
      * `1` -> Studio Quality (8-step Euler ODE, ~0.08x RTF — ~12x faster than real-time on CPU, default)
  - English Numbers & English Words:
      * ALL numbers (phone numbers in 5+5 breath groups, ages, dates, ordinals, times, decimals,
        percentages, currency, counts, Tamil-attached digits) are pre-expanded into natural
        English pronunciation (rendered in `indic-tiny-tts-tamil`'s native Tamil+Aytham `ஃப` phonology)
        BEFORE `indic_tiny_tts`'s text normalizer runs, so digits are pronounced in English rather than
        formal Tamil numerals.
      * Embedded & pure English words use a curated pronunciation override dictionary for medical /
        hospital / Tanglish terms combined with `indic_tiny_tts`'s native `latin-read-1.5` transliterator
        (`ta.tsv.gz` + `en_words.tsv.gz`) so arbitrary English words are pronounced crisply.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import re
import sys
import threading
import time
import unicodedata
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from scipy.signal import lfilter

from app.audio.processing import encode_wav_bytes
from app.config import Settings, get_settings, reload_env_settings
from app.models.manager import ModelManager, get_model_manager
from app.models.registry import ModelStatus
from app.services.tamil_normalizer import (
    _replace_latin_match,
    expand_initials_for_tamil_tts,
    format_phone_digits_for_tamil_tts,
    split_into_prosody_clauses,
)

logger = logging.getLogger(__name__)

INDIC_TINY_VOICE_PRESETS: Dict[int, str] = {
    0: "Female — Tamil & Tanglish (Indic Tiny TTS 24 kHz)",
    1: "Male — Tamil & Tanglish (Indic Tiny TTS 24 kHz)",
}

INDIC_TINY_TIER_PRESETS: Dict[int, str] = {
    0: "Fast Real-Time (4-step Matcha ODE 24 kHz — ~16x real-time)",
    1: "Studio Quality (8-step Matcha ODE 24 kHz — Highest Clarity, Default)",
}

# Backwards-compatible preset aliases
NINADA_VOICE_PRESETS = INDIC_TINY_VOICE_PRESETS
NINADA_TIER_PRESETS = INDIC_TINY_TIER_PRESETS
POCKET_VOICE_PRESETS = INDIC_TINY_VOICE_PRESETS
POCKET_QUALITY_PRESETS = INDIC_TINY_TIER_PRESETS

# Tamil Unicode digits (௦..௯) -> ASCII 0..9
_TAMIL_DIGIT_TRANS = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")

# Crisp Tamil-script English number words tuned for `indic-tiny-tts-tamil`'s native vocab (incl. `ஃப` for 'f')
_EN_DIGITS_TA: Dict[str, str] = {
    "0": "ஜீரோ",
    "1": "ஒன்",
    "2": "டூ",
    "3": "த்ரீ",
    "4": "ஃபோர்",
    "5": "ஃபைவ்",
    "6": "சிக்ஸ்",
    "7": "செவன்",
    "8": "எய்ட்",
    "9": "நைன்",
}

_EN_ONES_TA: Tuple[str, ...] = (
    "ஜீரோ", "ஒன்", "டூ", "த்ரீ", "ஃபோர்", "ஃபைவ்", "சிக்ஸ்", "செவன்", "எய்ட்", "நைன்",
    "டென்", "இலெவன்", "ட்வெல்வ்", "தேர்ட்டீன்", "ஃபோர்ட்டீன்", "ஃபிஃப்டீன்", "சிக்ஸ்டீன்",
    "செவன்டீன்", "எய்ட்டீன்", "நைன்டீன்",
)

_EN_TENS_TA: Tuple[str, ...] = (
    "", "", "ட்வென்ட்டி", "தர்ட்டி", "ஃபார்ட்டி", "ஃபிஃப்டி", "சிக்ஸ்டி", "செவன்ட்டி", "எய்ட்டி", "நைன்ட்டி",
)

_EN_ORDINAL_ONES_TA: Dict[int, str] = {
    1: "ஃபர்ஸ்ட்",
    2: "செகண்ட்",
    3: "தேர்ட்",
    4: "ஃபோர்த்",
    5: "ஃபிஃப்த்",
    6: "சிக்ஸ்த்",
    7: "செவன்த்",
    8: "எய்த்",
    9: "நைன்த்",
    10: "டென்த்",
    11: "இலெவன்த்",
    12: "ட்வெல்ஃப்த்",
    13: "தேர்ட்டீன்த்",
    14: "ஃபோர்ட்டீன்த்",
    15: "ஃபிஃப்டீன்த்",
    16: "சிக்ஸ்டீன்த்",
    17: "செவன்டீன்த்",
    18: "எய்ட்டீன்த்",
    19: "நைன்டீன்த்",
    20: "ட்வென்ட்டியத்",
    30: "தர்ட்டியத்",
}

_EN_MONTHS_TA: Dict[int, str] = {
    1: "ஜனவரி",
    2: "ஃபெப்ரவரி",
    3: "மார்ச்",
    4: "ஏப்ரல்",
    5: "மே",
    6: "ஜூன்",
    7: "ஜூலை",
    8: "ஆகஸ்ட்",
    9: "செப்டம்பர்",
    10: "அக்டோபர்",
    11: "நவம்பர்",
    12: "டிசம்பர்",
}

# Curated overrides for English words where `indic_tiny_tts`'s fallback rule transliterator stumbles
# (all other English words pass cleanly to `indic_tiny_tts`'s built-in `latin-read-1.5` lexicon + G2P).
_INDIC_TINY_EN_OVERRIDES: Dict[str, str] = {
    # Hospital / booking / conversation terms
    "rahul": "ராகுல்",
    "gemma": "ஜெம்மா",
    "multispeciality": "மல்டி ஸ்பெஷாலிட்டி",
    "multispecialty": "மல்டி ஸ்பெஷாலிட்டி",
    "speciality": "ஸ்பெஷாலிட்டி",
    "specialty": "ஸ்பெஷாலிட்டி",
    "hospital": "ஹாஸ்பிடல்",
    "appointment": "அப்பாயின்ட்மெண்ட்",
    "appointments": "அப்பாயின்ட்மெண்ட்ஸ்",
    "reschedule": "ரீஷெட்யூல்",
    "rescheduled": "ரீஷெட்யூல்ட்",
    "rescheduling": "ரீஷெட்யூலிங்",
    "cancel": "கேன்சல்",
    "cancelled": "கேன்சல்ட்",
    "canceled": "கேன்சல்ட்",
    "cancelling": "கேன்சலிங்",
    "cancellation": "கேன்சலேஷன்",
    "revoke": "ரிவோக்",
    "revoked": "ரிவோக்",
    "revoking": "ரிவோக்கிங்",
    "restore": "ரீஸ்டோர்",
    "restored": "ரீஸ்டோர்",
    "confirm": "கன்ஃபார்ம்",
    "confirmed": "கன்ஃபார்ம்ட்",
    "confirmation": "கன்ஃபர்மேஷன்",
    "booked": "புக்ட்",
    "booking": "புக்கிங்",
    "patient": "பேஷண்ட்",
    "patients": "பேஷண்ட்ஸ்",
    "doctor": "டாக்டர்",
    "doctors": "டாக்டர்ஸ்",
    "phone": "ஃபோன்",
    "number": "நம்பர்",
    "details": "டீட்டெயில்ஸ்",
    "detail": "டீட்டெயில்",
    "available": "அவைலபிள்",
    "emergency": "எமர்ஜென்சி",
    "ambulance": "ஆம்புலன்ஸ்",
    "reception": "ரிசெப்ஷன்",
    "checkup": "செக்கப்",
    "consultation": "கன்சல்டேஷன்",
    "consult": "கன்சல்ட்",
    "registered": "ரெஜிஸ்டர்ட்",
    "register": "ரெஜிஸ்டர்",
    # Medical symptoms & specialties
    "fever": "ஃபீவர்",
    "cough": "காஃப்",
    "cold": "கோல்ட்",
    "headache": "ஹெடேக்",
    "stomach": "ஸ்டமக்",
    "stomachache": "ஸ்டமக் ஏக்",
    "toothache": "டூத் ஏக்",
    "backache": "பேக் ஏக்",
    "dentist": "டென்டிஸ்ட்",
    "dental": "டென்டல்",
    "rheumatoid": "ருமட்டாய்ட்",
    "arthritis": "ஆர்த்ரைடிஸ்",
    "orthopedic": "ஆர்த்தோபீடிக்",
    "ortho": "ஆர்த்தோ",
    "cardiology": "கார்டியாலஜி",
    "neurology": "நியூராலஜி",
    "dermatology": "டெர்மட்டாலஜி",
    "gynecology": "கைனகாலஜி",
    "pediatrics": "பீடியாட்ரிக்ஸ்",
    "physiotherapy": "ஃபிசியோதெரபி",
    "diabetes": "டயாபடிஸ்",
    "thyroid": "தைராய்டு",
    "allergy": "அலர்ஜி",
    "asthma": "ஆஸ்துமா",
    "migraine": "மைக்ரேன்",
    "prescription": "ப்ரிஸ்க்ரிப்ஷன்",
    "medicine": "மெடிசின்",
    "medicines": "மெடிசின்ஸ்",
    "tablet": "டேப்லெட்",
    "tablets": "டேப்லெட்ஸ்",
    "paracetamol": "பாராசிட்டமால்",
    "vaccine": "வேக்சின்",
    "vaccination": "வேக்சினேஷன்",
    "surgery": "சர்ஜரி",
    "pharmacy": "ஃபார்மசி",
    "insurance": "இன்சூரன்ஸ்",
    "xray": "எக்ஸ் ரே",
    "x-ray": "எக்ஸ் ரே",
    "mri": "எம் ஆர் ஐ",
    "ct": "சி டி",
    "ecg": "இ சி ஜி",
    "icu": "ஐ சி யூ",
    "opd": "ஓ பி டி",
    "ent": "இ என் டி",
    "bp": "பி பி",
    # Calendar & time words
    "january": "ஜனவரி",
    "february": "ஃபெப்ரவரி",
    "friday": "ஃப்ரைடே",
    "tomorrow": "டுமாரோ",
    "yesterday": "எஸ்டர்டே",
    "today": "டுடே",
    "am": "ஏ எம்",
    "pm": "பி எம்",
    # Common everyday English / tech / abbreviations
    "ai": "ஏ ஐ",
    "cpu": "சி பி யூ",
    "gpu": "ஜி பி யூ",
    "ram": "ராம்",
    "gb": "ஜி பி",
    "mb": "எம் பி",
    "wifi": "வைஃபை",
    "wi-fi": "வைஃபை",
    "whatsapp": "வாட்ஸ்அப்",
    "youtube": "யூடியூப்",
    "google": "கூகுள்",
    "ok": "ஓகே",
    "okay": "ஓகே",
    "bye": "பாய்",
    "hi": "ஹாய்",
    "hello": "ஹலோ",
    "thanks": "தேங்க்ஸ்",
    "sorry": "ஸாரி",
    "please": "ப்ளீஸ்",
    "welcome": "வெல்கம்",
    "thirteen": "தேர்ட்டீன்",
    "eighteen": "எய்ட்டீன்",
    "fourteenth": "ஃபோர்ட்டீன்த்",
    "fifteenth": "ஃபிஃப்டீன்த்",
    "past": "பாஸ்ட்",
    "digit": "டிஜிட்",
    "digits": "டிஜிட்ஸ்",
    "wait": "வெயிட்",
    "slow": "ஸ்லோ",
}

# Tamil-script Tanglish loanwords with denser clusters that benefit from slightly gentler pacing
_TANGLISH_LOANWORD_RE = re.compile(
    r"அப்பாயிண்ட்மென்ட்|அப்பாயின்ட்மெண்ட்|ரீஷெட்யூல்|கேன்சலேஷன்|கேன்சல்|ரெஜிஸ்டர்ட்|ஸ்பெஷாலிட்டி|"
    r"ஹாஸ்பிடல்|ஹாஸ்பிட்டல்|கன்ஃபார்ம்|கன்ஃபர்ம்|கன்பார்ம்|அவைலபிள|டீடெயில்ஸ்|டீட்டெயில்ஸ்|எமர்ஜென்சி|கன்சல்ட்|"
    r"ரீஸ்டோர்|ரிவோக்|பேஷன்ட்|பேஷண்ட்|புக்கிங்|ஆம்புலன்|சஜெஸ்ட்|அப்டேட்|ரெக்வெஸ்ட்|"
    r"பிராசஸ்|கனெக்ட்|வெயிட்|கரெக்ட்|கிளியரா|ஆக்டிவ்|காண்டாக்ட்|இஷ்யூ|"
    r"டாக்டர்|டேட்|போன்|ஃபோன்|நம்பர்|ஹெல்ப்|சர்வர்|வாய்ஸ்|லைன்ல|தாங்க்ஸ்|தேங்க்ஸ்|சாரி|ஸாரி"
)
_LONG_TANGLISH_RE = re.compile(
    r"அப்பாயிண்ட்மென்ட்|அப்பாயின்ட்மெண்ட்|ரீஷெட்யூல்|கேன்சலேஷன்|ரெஜிஸ்டர்ட்|ஸ்பெஷாலிட்டி|"
    r"ஹாஸ்பிடல்|ஹாஸ்பிட்டல்|எமர்ஜென்சி|அவைலபிள|டீடெயில்ஸ்|டீட்டெயில்ஸ்|காண்டாக்ட்"
)

_GROUPED_PHONE_RE = re.compile(r"(?<!\d)(\+91[\s\-]*)?(\d{3,5}(?:[\s\-]+\d{2,5}){1,3})(?!\d)")
_TIME_RE = re.compile(
    r"(?<!\d)(\d{1,2}):(\d{2})(?:\s*(a\.?m\.?|p\.?m\.?))?(?=-|[^\w]|$)",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"(?<!\d)(20\d{2}|19\d{2})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")
_DMY_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})[-/](\d{1,2})[-/](20\d{2}|19\d{2})(?!\d)")
_ORDINAL_RE = re.compile(r"(?<!\d)(\d{1,2})(st|nd|rd|th)\b", re.IGNORECASE)
_CURRENCY_RS_RE = re.compile(r"(?:₹|Rs\.?\s*)(\d+(?:,\d+)*(?:\.\d+)?)", re.IGNORECASE)
_CURRENCY_USD_RE = re.compile(r"\$(\d+(?:,\d+)*(?:\.\d+)?)")
_PERCENT_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)\s*%")
_COMMA_NUM_RE = re.compile(r"(?<!\d)\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)")
_EN_WORD_RE = re.compile(r"\b([A-Za-z]+(?:-[A-Za-z]+)?)\b")
_HYPHEN_TAMIL_SUFFIX_RE = re.compile(r"([A-Za-z\u0B80-\u0BFF]+)-([\u0B80-\u0BFF]+)")

_TA_PULLI = "\u0BCD"
_TA_INDEP_VOWEL_TO_SIGN: Dict[str, str] = {
    "அ": "",
    "ஆ": "ா",
    "இ": "ி",
    "ஈ": "ீ",
    "உ": "ு",
    "ஊ": "ூ",
    "எ": "ெ",
    "ஏ": "ே",
    "ஐ": "ை",
    "ஒ": "ொ",
    "ஓ": "ோ",
    "ஔ": "ௌ",
}
_TA_FRONT_VOWELS = frozenset({"ி", "ீ", "ெ", "ே", "ை", "இ", "ஈ", "எ", "ஏ", "ஐ"})
_TA_DOUBLING_STOPS = frozenset({"ட", "க", "ப", "த", "ற"})


def fuse_tamil_sandhi(stem_ta: str, suffix_ta: str) -> str:
    """Morphologically fuse a Tamil-script stem with a Tamil case/clitic suffix (புணர்ச்சி).

    Examples:
      - 'அப்டேட்' + 'க்கு' -> 'அப்டேட்டுக்கு'
      - 'அவைலபிள்' + 'ஆ' -> 'அவைலபிளா'
      - 'ஸ்லோ' + 'ஆ' -> 'ஸ்லோவா'
      - 'டேட்' + 'க்கு' -> 'டேட்டுக்கு'
      - 'டேட்' + 'ல' -> 'டேட்ல'
      - 'ஓகே' + 'ங்க' -> 'ஓகேங்க'
      - 'டாக்டர்' + 'அ' -> 'டாக்டர'
      - 'டிஜிட்ஸ்' + 'உம்' -> 'டிஜிட்ஸும்'
      - 'ஆம்புலன்ஸ்' + 'க்கு' -> 'ஆம்புலன்ஸுக்கு'
      - 'ராகுல்' + 'க்கு' -> 'ராகுலுக்கு'
    """
    stem = stem_ta.strip()
    suf = suffix_ta.strip()
    if not stem or not suf:
        return f"{stem}{suf}"

    first_ch = suf[0]
    # 1. Vowel-initial suffix (-ஆ, -அ, -உம், -ஆன்னு, -ஆம், -ஓட, -இல், etc.)
    if first_ch in _TA_INDEP_VOWEL_TO_SIGN:
        v_sign = _TA_INDEP_VOWEL_TO_SIGN[first_ch]
        rest = suf[1:]
        if stem.endswith(_TA_PULLI) and len(stem) >= 2:
            base_cons = stem[-2]
            # Double final stop 'ட்' after a single vowel (e.g., 'டேட்'+'ஆ' -> 'டேட்டா', 'சைட்'+'ஆ' -> 'சைட்டா')
            if base_cons == "ட" and len(stem) >= 3 and stem[-3] != _TA_PULLI:
                return f"{stem}ட{v_sign}{rest}"
            return f"{stem[:-1]}{v_sign}{rest}"
        # Vowel-ending stem -> insert Tamil glide ('ய்' after front vowels, 'வ்' after back/central vowels)
        glide = "ய" if stem[-1] in _TA_FRONT_VOWELS else "வ"
        return f"{stem}{glide}{v_sign}{rest}"

    # 2. Dative suffixes (-க்கு, -க்காக)
    if suf.startswith(("க்கு", "க்காக")):
        if stem.endswith(_TA_PULLI) and len(stem) >= 2:
            base_cons = stem[-2]
            # Double final stop consonant after a vowel (e.g. 'அப்டேட்'+'க்கு' -> 'அப்டேட்டுக்கு', 'டேட்'+'க்கு' -> 'டேட்டுக்கு')
            if base_cons in _TA_DOUBLING_STOPS and len(stem) >= 3 and stem[-3] != _TA_PULLI:
                return f"{stem}{base_cons}ு{suf}"
            # Epenthetic 'ு' after consonant clusters/liquids/sibilants/nasals ('வார்டுக்கு', 'ஆம்புலன்ஸுக்கு', 'ராகுலுக்கு', 'டைமுக்கு')
            return f"{stem[:-1]}ு{suf}"
        return f"{stem}{suf}"

    # 3. '-குள்ள' after sibilant plural ('டேஸ்'+'குள்ள' -> 'டேஸுக்குள்ள')
    if suf.startswith("குள்ள") and stem.endswith(f"ஸ{_TA_PULLI}"):
        return f"{stem[:-1]}ுக்{suf}"

    # 4. All other consonant-initial suffixes (-ல, -ங்க, -னு, -கிட்ட, -தான், etc.) -> seamless join
    return f"{stem}{suf}"


def _en_int_to_ta(n: int) -> str:
    """Convert a non-negative integer into crisp Tamil-script English pronunciation."""
    if n < 0:
        return "மைனஸ் " + _en_int_to_ta(-n)
    if n < 20:
        return _EN_ONES_TA[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _EN_TENS_TA[t] if r == 0 else f"{_EN_TENS_TA[t]} {_EN_ONES_TA[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_EN_ONES_TA[h]} ஹண்ட்ரெட்" if r == 0 else f"{_EN_ONES_TA[h]} ஹண்ட்ரெட் {_en_int_to_ta(r)}"
    if 1900 <= n <= 2099:
        hi, lo = divmod(n, 100)
        if lo == 0:
            return f"{_en_int_to_ta(hi // 10)} தவுசண்ட்" if hi == 20 else f"{_en_int_to_ta(hi)} ஹண்ட்ரெட்"
        if lo < 10:
            return f"{_en_int_to_ta(hi)} ஓ {_EN_ONES_TA[lo]}" if hi != 20 else f"டூ தவுசண்ட் {_EN_ONES_TA[lo]}"
        return f"{_en_int_to_ta(hi)} {_en_int_to_ta(lo)}"
    if n < 1_000_000:
        k, r = divmod(n, 1000)
        return f"{_en_int_to_ta(k)} தவுசண்ட்" if r == 0 else f"{_en_int_to_ta(k)} தவுசண்ட் {_en_int_to_ta(r)}"
    return " ".join(_EN_DIGITS_TA[d] for d in str(n))


def _en_ordinal_to_ta(n: int) -> str:
    if n in _EN_ORDINAL_ONES_TA:
        return _EN_ORDINAL_ONES_TA[n]
    if 21 <= n <= 99:
        t, r = divmod(n, 10)
        if r == 0:
            return _EN_TENS_TA[t] + "யத்"
        if r in _EN_ORDINAL_ONES_TA:
            return f"{_EN_TENS_TA[t]} {_EN_ORDINAL_ONES_TA[r]}"
    return _en_int_to_ta(n)


def _en_decimal_to_ta(token: str) -> str:
    clean = token.replace(",", "")
    if "." in clean:
        left, right = clean.split(".", 1)
        left_w = _en_int_to_ta(int(left)) if left else "ஜீரோ"
        right_w = " ".join(_EN_DIGITS_TA[d] for d in right if d.isdigit())
        return f"{left_w} பாயிண்ட் {right_w}".strip()
    return _en_int_to_ta(int(clean))


def _format_phone_english_ta(digits: str, *, include_plus91: bool = False) -> str:
    """Format a 7-12 digit phone number in crisp English digits with a calm 5+5 comma pause."""
    clean = re.sub(r"\D", "", digits)
    if not clean:
        return ""
    words = [_EN_DIGITS_TA[d] for d in clean if d in _EN_DIGITS_TA]
    if len(words) == 10:
        body = f"{' '.join(words[:5])}, {' '.join(words[5:])}"
    elif len(words) == 12 and clean.startswith("91"):
        body = f"நைன் ஒன், {' '.join(words[2:7])}, {' '.join(words[7:])}"
    elif len(words) >= 8:
        mid = len(words) // 2
        body = f"{' '.join(words[:mid])}, {' '.join(words[mid:])}"
    else:
        body = " ".join(words)
    return f"பிளஸ் நைன் ஒன், {body}" if include_plus91 else body


def expand_numbers_to_english_for_indic_tts(text: str, *, phone_lang: str = "en") -> str:
    """Expand ALL numbers (phones, ages, dates, times, decimals, currency, ordinals) into English speech.

    Emits `indic-tiny-tts-tamil`-native Tamil-script English words (with `ஃப` for 'f') BEFORE
    `indic_tiny_tts`'s own textnorm runs, preventing digits from being converted into formal Tamil numerals.
    If `phone_lang='ta'` is explicitly requested, phone numbers use Tamil digits while other numbers stay English.
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text).translate(_TAMIL_DIGIT_TRANS)

    # Separate digits glued directly to Tamil script (e.g. "30வயசு", "108க்கு", "வயசு28")
    s = re.sub(r"([\u0B80-\u0BFF])(\d)", r"\1 \2", s)
    s = re.sub(r"(\d)([\u0B80-\u0BFF])", r"\1 \2", s)

    # 1. Currency (₹500, Rs. 500, $100)
    s = _CURRENCY_RS_RE.sub(lambda m: f" {_en_decimal_to_ta(m.group(1))} ரூபீஸ் ", s)
    s = _CURRENCY_USD_RE.sub(lambda m: f" {_en_decimal_to_ta(m.group(1))} டாலர்ஸ் ", s)

    # 2. Times (10:30 AM, 9:00 PM, 10:05)
    def _repl_time(m: re.Match[str]) -> str:
        hh = int(m.group(1))
        mm = int(m.group(2))
        ampm_raw = (m.group(3) or "").lower().replace(".", "")
        if mm == 0:
            base = f"{_en_int_to_ta(hh)} ஓ க்ளாக்"
        elif mm < 10:
            base = f"{_en_int_to_ta(hh)} ஓ {_EN_ONES_TA[mm]}"
        else:
            base = f"{_en_int_to_ta(hh)} {_en_int_to_ta(mm)}"
        if ampm_raw == "am":
            return f" {base}, ஏ எம் "
        if ampm_raw == "pm":
            return f" {base}, பி எம் "
        return f" {base} "

    s = _TIME_RE.sub(_repl_time, s)

    # 3. Percentages (25%, 98.6%)
    s = _PERCENT_RE.sub(lambda m: f" {_en_decimal_to_ta(m.group(1))} பர்சன்ட் ", s)

    # 4. Full numeric dates (YYYY-MM-DD / DD-MM-YYYY / DD/MM/YYYY)
    def _repl_iso_date(m: re.Match[str]) -> str:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f" {_EN_MONTHS_TA[month]} {_en_int_to_ta(day)}, {_en_int_to_ta(year)} "
        return m.group(0)

    def _repl_dmy_date(m: re.Match[str]) -> str:
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f" {_EN_MONTHS_TA[month]} {_en_int_to_ta(day)}, {_en_int_to_ta(year)} "
        return m.group(0)

    s = _ISO_DATE_RE.sub(_repl_iso_date, s)
    s = _DMY_DATE_RE.sub(_repl_dmy_date, s)

    # 5. Ordinals (1st, 2nd, 12th, 14th, 21st)
    s = _ORDINAL_RE.sub(lambda m: f" {_en_ordinal_to_ta(int(m.group(1)))} ", s)

    # 6. Grouped phone numbers (+91 98765 43210, 70106-23482, 70106 23482)
    def _repl_grouped_phone(m: re.Match[str]) -> str:
        prefix = m.group(1) or ""
        body = m.group(2)
        digits = re.sub(r"\D", "", body)
        if len(digits) < 7 or len(digits) > 12:
            return m.group(0)
        if phone_lang == "ta":
            spoken = format_phone_digits_for_tamil_tts(digits, include_plus91=bool(prefix), phone_lang="ta")
            return f" {spoken.replace('|', ',')} "
        return f" {_format_phone_english_ta(digits, include_plus91=bool(prefix))} "

    s = _GROUPED_PHONE_RE.sub(_repl_grouped_phone, s)

    # 7. Comma-formatted integers/decimals (1,500, 12,000)
    s = _COMMA_NUM_RE.sub(lambda m: f" {_en_decimal_to_ta(m.group(0))} ", s)

    # 8. Remaining numbers (unspaced phones, leading-zero codes, decimals, 108 emergency, ages, dates, counts)
    def _repl_num(m: re.Match[str]) -> str:
        tok = m.group(0)
        if "." in tok:
            return f" {_en_decimal_to_ta(tok)} "
        if len(tok) >= 7:
            if phone_lang == "ta":
                spoken = format_phone_digits_for_tamil_tts(tok, phone_lang="ta")
                return f" {spoken.replace('|', ',')} "
            return f" {_format_phone_english_ta(tok)} "
        if len(tok) > 1 and tok.startswith("0"):
            return " " + " ".join(_EN_DIGITS_TA[d] for d in tok) + " "
        if tok == "108":
            return " ஒன் ஜீரோ எய்ட் "
        return f" {_en_int_to_ta(int(tok))} "

    s = re.sub(r"(?<!\d)\d+(?:\.\d+)?(?!\d)", _repl_num, s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _effective_clause_length_scale(clause_text: str, base_ls: float) -> float:
    """Apply a subtle pacing cushion on Tanglish-dense Tamil clauses for crisp consonant clarity."""
    hits = _TANGLISH_LOANWORD_RE.findall(clause_text)
    if not hits:
        return max(0.55, min(1.8, base_ls))
    bonus = 0.04 if (len(hits) >= 2 or _LONG_TANGLISH_RE.search(clause_text)) else 0.02
    return max(0.55, min(1.8, base_ls + bonus))


def _apply_dc_blocker_1pole(
    pcm: np.ndarray,
    r: float = 0.9965,
    state: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Causal 1-pole DC blocking filter (fc ≈ 13.3 Hz @ 24 kHz)."""
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.size == 0:
        return arr, state
    x_prev, y_prev = state
    b = np.array([1.0, -1.0], dtype=np.float32)
    a = np.array([1.0, -float(r)], dtype=np.float32)
    zi = np.array([-x_prev + float(r) * y_prev], dtype=np.float32)
    filtered, _ = lfilter(b, a, arr, zi=zi)
    out = np.asarray(filtered, dtype=np.float32)
    return out, (float(arr[-1]), float(out[-1]))


def _ensure_indic_tiny_importable(model_dir: Path) -> bool:
    """Add `model_dir` to sys.path so the bundled `indic_tiny_tts` package imports cleanly."""
    if not (model_dir / "indic_tiny_tts" / "__init__.py").is_file():
        return False
    dir_str = str(model_dir.resolve())
    if dir_str not in sys.path:
        sys.path.insert(0, dir_str)
    return True


@dataclass
class TTSResult:
    wav_bytes: bytes
    sample_rate: int
    duration_s: float
    generation_ms: float
    normalized_text: str
    speaker_id: int
    emotion_id: int


class TTSServiceError(RuntimeError):
    """Raised when sulabhkatiyar/indic-tiny-tts-tamil ONNX cannot load or synthesize speech."""


class IndicTinyTamilTTSService:
    """Local ONNX Runtime Indic Tiny TTS Tamil (24 kHz Matcha-TTS + Vocos) neural TTS service."""

    MODEL_ID = "indic_tiny_tts"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_manager = model_manager or get_model_manager()
        self._lock = threading.RLock()

        self._engine: Optional[Any] = None  # TinyTTSOnnx instance
        self._textnorm_mod: Optional[Any] = None
        self._vocab_chars: Optional[set] = None
        self._sample_rate: int = 24000
        self._model_dir: Optional[Path] = None

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def _build_session_options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        threads = 2 if self.settings.low_memory_mode else self.settings.ort_num_threads
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.enable_mem_pattern = not self.settings.low_memory_mode
        opts.enable_cpu_mem_arena = not self.settings.low_memory_mode
        return opts

    def _ensure_textnorm_ready(self) -> bool:
        """Lazily load `indic_tiny_tts.textnorm` + vocab even if ONNX sessions are not yet loaded."""
        if self._textnorm_mod is not None and self._vocab_chars is not None:
            return True
        model_dir = self._model_dir or self.model_manager.get_model_dir(self.MODEL_ID)
        if not _ensure_indic_tiny_importable(model_dir):
            return False
        try:
            from indic_tiny_tts import textnorm as tn  # type: ignore[import-not-found]
            cfg_path = model_dir / "config.json"
            if cfg_path.is_file():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                self._vocab_chars = tn.vocab_of(cfg["vocab"]["symbols"])
            self._textnorm_mod = tn
            self._model_dir = model_dir
            return True
        except Exception as exc:
            logger.debug("Could not lazily initialize indic_tiny_tts.textnorm: %s", exc)
            return False

    def load(self, download_if_missing: bool = True) -> None:
        with self._lock:
            if self.is_loaded:
                return

            ok, missing, _ = self.model_manager.verify_files(self.MODEL_ID)
            if not ok:
                if download_if_missing:
                    self.model_manager.ensure_downloaded(self.MODEL_ID)
                else:
                    raise TTSServiceError(
                        f"Indic Tiny TTS Tamil ONNX files missing: {missing}. Download the model first."
                    )

            model_dir = self.model_manager.get_model_dir(self.MODEL_ID)
            self._model_dir = model_dir
            self.model_manager.set_runtime_state(
                self.MODEL_ID,
                status=ModelStatus.LOADING,
                loaded_in_memory=False,
                error=None,
            )

            t0 = time.perf_counter()
            try:
                if not _ensure_indic_tiny_importable(model_dir):
                    raise TTSServiceError(
                        f"Bundled indic_tiny_tts package not found in {model_dir}. Re-download the model."
                    )

                from indic_tiny_tts import textnorm as tn  # type: ignore[import-not-found]
                from indic_tiny_tts.export.onnx_infer import GRAPHS, ONNX_DIR, TinyTTSOnnx  # type: ignore[import-not-found]
                from indic_tiny_tts.frontend.tokenizer import Tokenizer  # type: ignore[import-not-found]

                # Construct TinyTTSOnnx without double-loading sessions, using our tuned ORT SessionOptions
                cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
                manifest = json.loads((model_dir / ONNX_DIR / "onnx_manifest.json").read_text(encoding="utf-8"))

                engine = TinyTTSOnnx.__new__(TinyTTSOnnx)
                engine.config = cfg
                engine.manifest = manifest
                engine.lang = cfg["language"]
                engine.sample_rate = int(cfg["sample_rate"])
                engine.voices = dict(cfg["voices"])
                engine.default_voice = cfg.get("default_voice", next(iter(engine.voices)))
                engine.tokenizer = Tokenizer.from_dict(cfg["vocab"])
                syn = cfg.get("synthesis", {})
                engine.n_timesteps = int(syn.get("n_timesteps", 4))
                engine.temperature = float(syn.get("temperature", 0.667))
                engine.length_scale = dict(syn.get("length_scale", {}))
                engine.style = syn.get("style", "read")
                engine.pause_s = float(syn.get("sentence_pause_s", 0.15))
                engine.mel_mean, engine.mel_std = (np.float32(x) for x in cfg["mel_stats"])
                head = cfg["vocoder"]["head"]
                engine.n_fft = int(head["n_fft"])
                engine.hop = int(head["hop_length"])
                engine.padding = head.get("padding", "center")
                engine.frame_multiple = int(manifest["frame_multiple"])
                engine.max_tokens = int(manifest["max_tokens"])
                engine.ids = cfg["ids"]

                so = self._build_session_options()
                engine.threads = so.intra_op_num_threads
                engine.sessions = {
                    g: ort.InferenceSession(
                        str(model_dir / ONNX_DIR / f"{g}.onnx"),
                        sess_options=so,
                        providers=["CPUExecutionProvider"],
                    )
                    for g in GRAPHS
                }

                self._engine = engine
                self._textnorm_mod = tn
                self._vocab_chars = tn.vocab_of(engine.tokenizer.symbols)
                self._sample_rate = int(engine.sample_rate)

                default_voice, default_steps, _, _ = self._resolve_voice_and_steps(None, None)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.info(
                    "Loaded sulabhkatiyar/indic-tiny-tts-tamil ONNX (voice=%s, ode_steps=%d, sr=%d, graphs=%d) in %.1f ms",
                    default_voice,
                    default_steps,
                    self._sample_rate,
                    len(engine.sessions),
                    elapsed_ms,
                )
                self.model_manager.set_runtime_state(
                    self.MODEL_ID,
                    status=ModelStatus.READY,
                    loaded_in_memory=True,
                    error=None,
                    extra={
                        "sample_rate": self._sample_rate,
                        "default_voice": default_voice,
                        "default_ode_steps": default_steps,
                        "voices": sorted(engine.voices.keys()),
                        "load_time_ms": round(elapsed_ms, 2),
                        "execution_provider": "CPUExecutionProvider",
                    },
                )
            except MemoryError as exc:
                self._clear_sessions()
                msg = "Out of memory while loading Indic Tiny TTS Tamil ONNX model."
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise TTSServiceError(msg) from exc
            except Exception as exc:
                self._clear_sessions()
                msg = f"Failed to load sulabhkatiyar/indic-tiny-tts-tamil ONNX model: {exc}"
                logger.exception(msg)
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise TTSServiceError(msg) from exc

    def _clear_sessions(self) -> None:
        if self._engine is not None and hasattr(self._engine, "sessions"):
            self._engine.sessions.clear()
        self._engine = None

    def unload(self) -> None:
        with self._lock:
            if self.is_loaded:
                self._clear_sessions()
                gc.collect()
                logger.info("Unloaded Indic Tiny TTS Tamil ONNX models from memory.")
            ok, _, _ = self.model_manager.verify_files(self.MODEL_ID)
            self.model_manager.set_runtime_state(
                self.MODEL_ID,
                status=ModelStatus.NOT_DOWNLOADED if not ok else ModelStatus.LOADING,
                loaded_in_memory=False,
                error=None,
            )

    def _transliterate_en_token_to_ta(self, word: str) -> str:
        """Convert a single ASCII English token into Tamil script using overrides + indic_tiny_tts transliterator."""
        low = word.lower()
        if low in _INDIC_TINY_EN_OVERRIDES:
            return _INDIC_TINY_EN_OVERRIDES[low]
        if self._engine is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = self._engine.normalize(word).strip()
                if out and re.search(r"[\u0B80-\u0BFF]", out):
                    return out
        elif self._ensure_textnorm_ready() and self._textnorm_mod is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = self._textnorm_mod.normalize_for_inference(
                    word, "ta", latin="read", reading="translit"
                )
                out = res.text.strip()
                if self._vocab_chars is not None:
                    out, _ = self._textnorm_mod.fit_vocab(out, self._vocab_chars)
                out = out.strip()
                if out and re.search(r"[\u0B80-\u0BFF]", out):
                    return out
        return _replace_latin_match(re.match(r".*", word))  # type: ignore[arg-type]

    def _preprocess_english_and_numbers(self, text: str, *, phone_lang: str = "en") -> str:
        """Prepare Tamil, Tanglish, or pure-English text for crisp English numbers, words & Tamil sandhi."""
        if not text:
            return ""
        s = unicodedata.normalize("NFC", text).strip()

        # 1. Expand common honorifics/titles & person initials ('Dr. S. Kumar', 'V. பானு', 'V.Banu')
        s = re.sub(r"\bdr\.?\s+", "டாக்டர் ", s, flags=re.IGNORECASE)
        s = re.sub(r"\bmr\.?\s+", "மிஸ்டர் ", s, flags=re.IGNORECASE)
        s = re.sub(r"\bmrs\.?\s+", "மிஸஸ் ", s, flags=re.IGNORECASE)
        s = re.sub(r"\bms\.?\s+", "மிஸ் ", s, flags=re.IGNORECASE)
        s = expand_initials_for_tamil_tts(s)

        # 2. Expand symbols cleanly into English words
        s = s.replace("&", " அண்ட் ").replace("—", ", ").replace("–", ", ")

        # 3. Expand ALL numbers into English pronunciation (phones, ages, dates, times, decimals, %)
        #    while preserving hyphen-attached Tamil suffixes (e.g., 'December 15-ல', '8 AM-ல', '10:30 AM-க்கு')
        s = expand_numbers_to_english_for_indic_tts(s, phone_lang=phone_lang)
        s = re.sub(r"\s+-([\u0B80-\u0BFF]+)", r"-\1", s)
        s = re.sub(r"\s*\|\s*", ", ", s)

        # 4. Morphologically fuse EVERY '<EnglishOrTamilStem>-<TamilSuffix>' using Tamil sandhi (புணர்ச்சி)
        #    so 'update-க்கு' -> 'அப்டேட்டுக்கு', 'available-ஆ' -> 'அவைலபிளா', 'OK-ங்க' -> 'ஓகேங்க',
        #    'date-ல' -> 'டேட்ல', 'slow-ஆ' -> 'ஸ்லோவா', 'ராகுல்-க்கு' -> 'ராகுலுக்கு'!
        def _fuse_hyphen_suffix(match: re.Match[str]) -> str:
            raw_stem = match.group(1)
            ta_suffix = match.group(2)
            if re.fullmatch(r"[A-Za-z]+", raw_stem):
                stem_ta = self._transliterate_en_token_to_ta(raw_stem)
            else:
                stem_ta = raw_stem
            return fuse_tamil_sandhi(stem_ta, ta_suffix)

        s = _HYPHEN_TAMIL_SUFFIX_RE.sub(_fuse_hyphen_suffix, s)

        # 5. Apply curated English pronunciation overrides for standalone English words
        def _override_en(match: re.Match[str]) -> str:
            raw = match.group(1)
            low = raw.lower()
            if low in _INDIC_TINY_EN_OVERRIDES:
                return _INDIC_TINY_EN_OVERRIDES[low]
            return raw

        s = _EN_WORD_RE.sub(_override_en, s)

        # Clean stray whitespace/commas
        s = re.sub(r"\s*,\s*", ", ", s)
        s = re.sub(r",{2,}", ",", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def normalize_clause(self, text: str, *, lang: Optional[str] = None, phone_lang: str = "en") -> str:
        """Prepare Tamil, Tanglish, or English text for Indic Tiny TTS Tamil's character tokenizer.

        Guarantees:
          - Numbers are pronounced in English by default (`phone_lang="en"`).
          - English words are rendered via curated overrides + `indic_tiny_tts`'s native `latin-read-1.5`
            transliterator so every character matches `indic-tiny-tts-tamil`'s trained Tamil vocabulary.
        """
        _ = lang
        if not text:
            return ""
        pre = self._preprocess_english_and_numbers(text, phone_lang=phone_lang)
        if not pre:
            return ""

        if self._engine is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = self._engine.normalize(pre)
        elif self._ensure_textnorm_ready() and self._textnorm_mod is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = self._textnorm_mod.normalize_for_inference(
                    pre, "ta", latin="read", reading="translit"
                )
                out = res.text
                if self._vocab_chars is not None:
                    out, _ = self._textnorm_mod.fit_vocab(out, self._vocab_chars)
        else:
            # Pure fallback if model_cache files are absent
            out = re.sub(r"[A-Za-z]+(?:['’][A-Za-z]+)?", _replace_latin_match, pre)
            out = "".join(
                ch for ch in out if ("\u0B80" <= ch <= "\u0BFF") or ch in " ,.!?;:-"
            )

        out = re.sub(r"\s*,\s*", ", ", out)
        out = re.sub(r",{2,}", ",", out)
        out = re.sub(r"\s+", " ", out).strip(" ,")
        if not re.search(r"[\u0B80-\u0BFF]", out):
            return ""
        return out

    def split_into_tts_clauses(
        self,
        text: str,
        *,
        max_clause_chars: int = 160,
        phone_lang: str = "en",
    ) -> List[Tuple[str, float, str]]:
        """Split text into `(normalized_clause, pause_after_s, 'ta')` tuples for smooth streaming."""
        if not text or not text.strip():
            return []

        # Pre-expand initials, numbers (in English!), and curated English words BEFORE sentence splitting
        # so initials ('V. பானு', 'Dr. S. Kumar') and decimals ('98.6') never split prematurely on '.'.
        pre = self._preprocess_english_and_numbers(text.strip(), phone_lang=phone_lang)
        if not pre:
            return []

        tokens = re.split(r"([.?!।]+|\n+)", pre)
        raw_segments: List[Tuple[str, float]] = []
        i = 0
        while i < len(tokens):
            seg = tokens[i].strip()
            delim = tokens[i + 1] if i + 1 < len(tokens) else ""
            i += 2
            if not seg:
                continue
            # Keep sentence-ending punctuation (?, !, .) on the segment so Matcha gets natural intonation!
            punct = ""
            if "?" in delim:
                punct = "?"
            elif "!" in delim:
                punct = "!"
            elif "." in delim or "।" in delim:
                punct = "."
            pause_s = 0.16 if delim else 0.0
            full_seg = f"{seg}{punct}" if punct else seg
            if len(full_seg) <= max_clause_chars:
                raw_segments.append((full_seg, pause_s))
            else:
                sub_clauses = split_into_prosody_clauses(seg, max_chars=max_clause_chars)
                for j, (sub, sub_pause) in enumerate(sub_clauses):
                    is_last = j == len(sub_clauses) - 1
                    sub_text = f"{sub}{punct}" if (is_last and punct) else sub
                    p = pause_s if is_last else min(sub_pause, 0.12)
                    raw_segments.append((sub_text, p))

        normalized: List[Tuple[str, float, str]] = []
        for seg, pause_s in raw_segments:
            norm = self.normalize_clause(seg, lang="ta", phone_lang=phone_lang)
            if norm:
                normalized.append((norm, pause_s, "ta"))
        return normalized

    @staticmethod
    def _compress_internal_pauses(
        wav: np.ndarray,
        sample_rate: int,
        *,
        max_pause_s: float = 0.26,
        keep_pause_s: float = 0.16,
        rms_thresh: float = 0.008,
    ) -> np.ndarray:
        """Shorten overly long internal dead-air pauses (>260 ms) into calm ~160 ms human breaths."""
        win = max(1, int(sample_rate * 0.015))
        n_frames = wav.size // win
        if n_frames < 8:
            return wav

        rms = np.sqrt(np.mean(np.square(wav[: n_frames * win].reshape(n_frames, win)), axis=1))
        is_sil = rms < rms_thresh
        max_sil_frames = max(2, int(round(max_pause_s / 0.015)))
        keep_samples = int(sample_rate * keep_pause_s)
        xfade = min(int(sample_rate * 0.012), keep_samples // 2)

        pieces: List[np.ndarray] = []
        pos = 0
        i = 0
        while i < n_frames:
            if not is_sil[i]:
                i += 1
                continue
            j = i
            while j < n_frames and is_sil[j]:
                j += 1
            if i > 0 and j < n_frames and (j - i) > max_sil_frames:
                sil_start = i * win
                sil_end = j * win
                half_keep = keep_samples // 2
                left_end = min(sil_end, sil_start + half_keep)
                right_start = max(left_end, sil_end - (keep_samples - half_keep))
                pieces.append(wav[pos:left_end])
                if xfade > 2 and pieces[-1].size >= xfade and (wav.size - right_start) >= xfade:
                    t = np.linspace(0.0, np.pi, xfade, dtype=np.float32)
                    fade_out = 0.5 * (1.0 + np.cos(t))
                    fade_in = 1.0 - fade_out
                    prev = pieces[-1].copy()
                    prev[-xfade:] = prev[-xfade:] * fade_out + wav[right_start : right_start + xfade] * fade_in
                    pieces[-1] = prev
                    pos = right_start + xfade
                else:
                    pos = right_start
            i = j

        if not pieces:
            return wav
        if pos < wav.size:
            pieces.append(wav[pos:])
        return np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)

    @staticmethod
    def _polish_waveform(wav: np.ndarray, sample_rate: int) -> np.ndarray:
        """Apply DC blocker, trim leading/trailing dead air, normalize loudness, and fade edges smoothly."""
        w = np.asarray(wav, dtype=np.float32).reshape(-1)
        if w.size < 64:
            return w

        w, _ = _apply_dc_blocker_1pole(w, r=0.9965)

        nz = np.where(np.abs(w) > 0.004)[0]
        if nz.size > 256:
            pad_lead = int(sample_rate * 0.010)
            pad_trail = int(sample_rate * 0.020)
            start = max(0, int(nz[0]) - pad_lead)
            end = min(w.size, int(nz[-1]) + pad_trail)
            w = w[start:end]

        active = w[np.abs(w) > 0.004]
        rms = float(np.sqrt(np.mean(np.square(active if active.size > 64 else w))))
        if rms > 1e-4:
            # Indic Tiny TTS female raw output averages ~0.035 RMS (male ~0.087) -> bring cleanly to ~0.22 RMS
            gain = min(8.0, 0.22 / rms)
            w = w * gain

        w = IndicTinyTamilTTSService._compress_internal_pauses(w, sample_rate)

        thresh = 0.78
        ceiling = 0.96
        abs_w = np.abs(w)
        over = abs_w > thresh
        if np.any(over):
            w = w.copy()
            w[over] = np.sign(w[over]) * (
                thresh + (ceiling - thresh) * np.tanh((abs_w[over] - thresh) / (ceiling - thresh))
            )

        fade_in_len = min(192, w.size // 4)
        fade_out_len = min(256, w.size // 4)
        if fade_in_len > 4:
            t_in = np.linspace(0.0, math.pi, fade_in_len, dtype=np.float32)
            w[:fade_in_len] *= 0.5 * (1.0 - np.cos(t_in))
        if fade_out_len > 4:
            t_out = np.linspace(0.0, math.pi, fade_out_len, dtype=np.float32)
            w[-fade_out_len:] *= 0.5 * (1.0 + np.cos(t_out))
        return np.ascontiguousarray(w, dtype=np.float32)

    def _resolve_voice_and_steps(
        self,
        speaker_id: Optional[int],
        emotion_id: Optional[int],
    ) -> Tuple[str, int, int, int]:
        live = reload_env_settings()
        sid_val = live.tts_speaker_id if speaker_id is None else int(speaker_id)
        voice = "male" if sid_val == 1 else "female"
        emo_val = live.tts_emotion_id if emotion_id is None else int(emotion_id)
        # 0 = Fast 4-step Euler ODE (~16x RT); 1 = Studio 8-step Euler ODE (~12x RT, default)
        ode_steps = 8 if (emo_val >= 1 and not self.settings.low_memory_mode) else 4
        return voice, ode_steps, sid_val, emo_val

    def _synthesize_single_clause(
        self,
        cleaned_clause: str,
        *,
        voice: str,
        ode_steps: int,
        length_scale: float,
    ) -> np.ndarray:
        assert self._engine is not None
        engine = self._engine
        engine.n_timesteps = int(ode_steps)
        spk = engine.voices[voice]
        eff_ls = _effective_clause_length_scale(cleaned_clause, float(length_scale))
        calibrated_ls = float(engine.length_scale.get(spk, 1.0)) * eff_ls

        rng = np.random.default_rng()
        noise = lambda shape: rng.standard_normal(shape, dtype=np.float32)  # noqa: E731

        # Already normalized by `normalize_clause`, so tokenize & run Matcha + Vocos directly
        chunks = engine._chunks(cleaned_clause)
        if not chunks:
            return np.zeros(0, dtype=np.float32)

        pieces: List[np.ndarray] = []
        sub_pause = np.zeros(int(engine.pause_s * engine.sample_rate), dtype=np.float32)
        for ch in chunks:
            ids = engine._ids(ch)
            out = engine.acoustic(ids, spk, calibrated_ls, noise)
            if out["mel_length"] < 2:
                continue
            wav = np.clip(engine.vocode(out["mel"]), -1.0, 1.0).astype(np.float32)
            if pieces:
                pieces.append(sub_pause)
            pieces.append(wav)
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)

    def synthesize_waveform_stream(
        self,
        text: str,
        *,
        chunk_frames: int = 6,
        first_chunk_frames: int = 10,
        speaker_id: Optional[int] = None,
        emotion_id: Optional[int] = None,
        length_scale: Optional[float] = None,
        phone_lang: str = "en",
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Iterator[Tuple[np.ndarray, int, float]]:
        """Stream 24 kHz float32 audio slices clause-by-clause using Indic Tiny TTS Tamil ONNX.

        Generates speech at ~0.06-0.08x RTF (~12-16x faster than real-time on CPU), so each
        clause completes in ~80-300 ms and streams in smooth ~480 ms slices over WebRTC.
        """
        _ = (chunk_frames, first_chunk_frames)
        if not text or not text.strip():
            raise TTSServiceError("Cannot synthesize empty text.")

        live = reload_env_settings()
        ls = float(length_scale) if length_scale is not None else float(live.tts_length_scale)
        ls = max(0.55, min(1.8, ls))
        voice, ode_steps, _, _ = self._resolve_voice_and_steps(speaker_id, emotion_id)

        with self._lock:
            if not self.is_loaded:
                self.load(download_if_missing=True)

            clauses = self.split_into_tts_clauses(text.strip(), max_clause_chars=160, phone_lang=phone_lang)
            if not clauses:
                raise TTSServiceError("Input text contains no synthesizable characters after normalization.")

            # Slice waveforms into ~0.48s WebRTC chunks so the DataChannel stays well under 64 KB
            slice_samples = int(self._sample_rate * 0.48)
            for idx, (clause_text, pause_s, _lang) in enumerate(clauses):
                if cancel_check is not None and cancel_check():
                    return
                t0 = time.perf_counter()
                raw_wav = self._synthesize_single_clause(
                    clause_text,
                    voice=voice,
                    ode_steps=ode_steps,
                    length_scale=ls,
                )
                if raw_wav.size < 64:
                    continue
                polished = self._polish_waveform(raw_wav, self._sample_rate)
                if idx < len(clauses) - 1 and pause_s > 0:
                    polished = np.concatenate(
                        [polished, np.zeros(int(self._sample_rate * pause_s), dtype=np.float32)]
                    )
                gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                pos = 0
                first_sub = True
                while pos < polished.size:
                    if cancel_check is not None and cancel_check():
                        return
                    end = min(polished.size, pos + slice_samples)
                    if polished.size - end < int(self._sample_rate * 0.12):
                        end = polished.size
                    chunk = np.ascontiguousarray(polished[pos:end], dtype=np.float32)
                    yield chunk, self._sample_rate, (gen_ms if first_sub else 0.0)
                    first_sub = False
                    pos = end

    def synthesize_waveform(
        self,
        text: str,
        *,
        unload_after: Optional[bool] = None,
        speaker_id: Optional[int] = None,
        emotion_id: Optional[int] = None,
        length_scale: Optional[float] = None,
        phone_lang: str = "en",
        is_continuation: bool = False,
    ) -> Tuple[np.ndarray, int, float, str]:
        """Generate 24 kHz float32 Tamil / Tanglish / English speech waveform via Indic Tiny TTS Tamil ONNX."""
        if not text or not text.strip():
            raise TTSServiceError("Cannot synthesize empty text.")

        should_unload = self.settings.low_memory_mode if unload_after is None else unload_after
        live = reload_env_settings()
        ls = float(length_scale) if length_scale is not None else float(live.tts_length_scale)
        ls = max(0.55, min(1.8, ls))
        voice, ode_steps, _, _ = self._resolve_voice_and_steps(speaker_id, emotion_id)

        with self._lock:
            if not self.is_loaded:
                self.load(download_if_missing=True)

            stripped_input = text.strip()
            normalized_clauses = self.split_into_tts_clauses(
                stripped_input, max_clause_chars=160, phone_lang=phone_lang
            )
            if not normalized_clauses:
                raise TTSServiceError(
                    "Input text contains no synthesizable Tamil or English characters after normalization."
                )

            t0 = time.perf_counter()
            audio_segments: List[np.ndarray] = []
            try:
                for idx, (clause_text, pause_s, _lang) in enumerate(normalized_clauses):
                    wav = self._synthesize_single_clause(
                        clause_text,
                        voice=voice,
                        ode_steps=ode_steps,
                        length_scale=ls,
                    )
                    if wav.size < 64:
                        continue
                    wav = self._polish_waveform(wav, self._sample_rate)
                    audio_segments.append(wav)
                    if idx < len(normalized_clauses) - 1 and pause_s > 0:
                        audio_segments.append(
                            np.zeros(int(self._sample_rate * pause_s), dtype=np.float32)
                        )
            except MemoryError as exc:
                self.unload()
                raise TTSServiceError(
                    "Out of memory during Indic Tiny TTS synthesis. Enable Low-Memory Mode."
                ) from exc
            except Exception as exc:
                raise TTSServiceError(f"Indic Tiny TTS ONNX inference failed: {exc}") from exc
            finally:
                if should_unload:
                    self.unload()

            if not audio_segments:
                raise TTSServiceError("Indic Tiny TTS produced empty audio output.")

            lead_pause_s = 0.005 if is_continuation else 0.010
            trail_pause_s = 0.070 if stripped_input.endswith((".", "?", "!", "।")) else 0.020
            lead_pad = np.zeros(int(self._sample_rate * lead_pause_s), dtype=np.float32)
            trail_pad = np.zeros(int(self._sample_rate * trail_pause_s), dtype=np.float32)
            full_waveform = np.concatenate([lead_pad, *audio_segments, trail_pad]).astype(np.float32)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            joined_norm = " ".join(c for c, _, _ in normalized_clauses)
            return full_waveform, self._sample_rate, round(elapsed_ms, 2), joined_norm

    def synthesize_wav(
        self,
        text: str,
        *,
        unload_after: Optional[bool] = None,
        speaker_id: Optional[int] = None,
        emotion_id: Optional[int] = None,
        length_scale: Optional[float] = None,
        phone_lang: str = "en",
        is_continuation: bool = False,
    ) -> TTSResult:
        _, _, sid_val, emo_val = self._resolve_voice_and_steps(speaker_id, emotion_id)
        waveform, sr, gen_ms, normalized = self.synthesize_waveform(
            text,
            unload_after=unload_after,
            speaker_id=sid_val,
            emotion_id=emo_val,
            length_scale=length_scale,
            phone_lang=phone_lang,
            is_continuation=is_continuation,
        )
        wav_bytes = encode_wav_bytes(waveform, sample_rate=sr)
        duration_s = round(float(waveform.shape[0]) / float(sr), 3)
        return TTSResult(
            wav_bytes=wav_bytes,
            sample_rate=sr,
            duration_s=duration_s,
            generation_ms=gen_ms,
            normalized_text=normalized,
            speaker_id=sid_val,
            emotion_id=emo_val,
        )


# Backwards-compatible aliases for tests & imports
NinadaTTSService = IndicTinyTamilTTSService
PocketTamilTTSService = IndicTinyTamilTTSService
RasaTamilTTSService = IndicTinyTamilTTSService
MmsTamilTTSService = IndicTinyTamilTTSService
RASA_SPEAKER_PRESETS = INDIC_TINY_VOICE_PRESETS
RASA_EMOTION_PRESETS = INDIC_TINY_TIER_PRESETS

_tts_instance: Optional[IndicTinyTamilTTSService] = None


def get_tts_service() -> IndicTinyTamilTTSService:
    global _tts_instance
    if _tts_instance is None:
        _tts_instance = IndicTinyTamilTTSService()
    return _tts_instance
