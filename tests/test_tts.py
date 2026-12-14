"""Automated tests for sulabhkatiyar/indic-tiny-tts-tamil 24 kHz ONNX TTS & English number/word normalization."""

from __future__ import annotations

import io
import numpy as np
import soundfile as sf

from app.services.tamil_normalizer import (
    normalize_tamil_for_mms_tts,
    number_to_tamil,
)
from app.services.tts_service import IndicTinyTamilTTSService
from tests.test_sentences import TAMIL_TEST_SENTENCES


def test_tamil_normalizer_handles_digits_3_and_8_and_mixed_english() -> None:
    assert number_to_tamil(38) == "முப்பத்தி எட்டு"
    norm = normalize_tamil_for_mms_tts("என்னிடம் 38 ரூபாய் உள்ளது. WiFi 100% ok!")
    assert "3" not in norm and "8" not in norm
    assert "முப்பத்தி எட்டு" in norm
    assert "நூறு சதவீதம்" in norm
    assert "வைபை" in norm


def test_indic_tiny_tts_onnx_synthesizes_tamil_tanglish_and_english_categories() -> None:
    tts = IndicTinyTamilTTSService()
    samples = [
        TAMIL_TEST_SENTENCES["greetings"][0],
        TAMIL_TEST_SENTENCES["numbers_and_dates"][0],
        "வணக்கம், Rahul Multi Speciality Hospital-ல இருந்து பேசுறேன். உங்களுக்கு appointment book பண்ணணுமா?",
        "Hello, welcome to Rahul Multi Speciality Hospital. Your appointment is confirmed for December 15 at 10:30 AM.",
    ]

    for sentence in samples:
        result = tts.synthesize_wav(sentence)
        assert result.sample_rate == 24000
        assert result.duration_s > 0.4
        assert result.generation_ms > 0
        assert len(result.wav_bytes) > 4000

        audio, sr = sf.read(io.BytesIO(result.wav_bytes), dtype="float32")
        assert sr == 24000
        rms = float(np.sqrt(np.mean(np.square(audio))))
        assert rms > 0.05, f"Synthesized audio RMS too quiet ({rms}) for {sentence!r}"

    # Verify both Female (0) and Male (1) voices synthesize cleanly
    res_f = tts.synthesize_wav("வணக்கம், உங்க phone number 7010623482.", speaker_id=0, emotion_id=1)
    res_m = tts.synthesize_wav("வணக்கம், உங்க phone number 7010623482.", speaker_id=1, emotion_id=0)
    assert res_f.speaker_id == 0 and res_f.duration_s > 0.8
    assert res_m.speaker_id == 1 and res_m.duration_s > 0.8


def test_indic_tiny_tts_pronounces_numbers_in_english_and_english_words() -> None:
    tts = IndicTinyTamilTTSService()
    tts.load(download_if_missing=False)

    text = "வணக்கம், Rahul Hospital-ல இருந்து பேசுறேன். Phone number 9876543210 correct-ஆ?"
    clauses = tts.split_into_tts_clauses(text)
    assert len(clauses) == 2
    for clause_txt, _, lang in clauses:
        assert lang == "ta"
        assert not any(ch.isdigit() for ch in clause_txt)

    norm1 = tts.normalize_clause("வணக்கம், Rahul Hospital-ல இருந்து பேசுறேன்.")
    norm2 = tts.normalize_clause("Phone number 9876543210 correct-ஆ?")
    assert "ராகுல்" in norm1 and "ஹாஸ்பிடல்" in norm1
    # Numbers are pronounced in English by default!
    assert "நைன் எய்ட் செவன் சிக்ஸ் ஃபைவ், ஃபோர் த்ரீ டூ ஒன் ஜீரோ" in norm2
    assert "கரெக்டா" in norm2
    assert tts.normalize_clause("... ?!") == ""

    # Pure English sentences also transliterate cleanly into Indic Tiny TTS Tamil phonetics
    en_norm = tts.normalize_clause("Hello, welcome to Rahul Hospital. Appointment on December 15 at 10:30 AM.")
    assert "ஹலோ" in en_norm
    assert "வெல்கம்" in en_norm
    assert "அப்பாயின்ட்மெண்ட்" in en_norm
    assert "டிசம்பர்" in en_norm
    assert "ஃபிஃப்டீன்" in en_norm
    assert "டென் தர்ட்டி" in en_norm
    assert "ஏ எம்" in en_norm
    assert not any(ch.isdigit() for ch in en_norm)

    result = tts.synthesize_wav("வணக்கம், appointment book பண்ணணுமா?")
    assert result.duration_s > 1.0


def test_realtime_2_to_3_word_streaming_phrase_extractor() -> None:
    from app.api.ws import _extract_ready_sentences

    ready, rem = _extract_ready_sentences("ஹலோ, நான் ராகுல்", is_first=True)
    assert ready == []
    assert rem == "ஹலோ, நான் ராகுல்"

    ready, rem = _extract_ready_sentences("ஹலோ, நான் ராகுல்ஸ் ", is_first=True)
    assert ready == ["ஹலோ, நான் ராகுல்ஸ்"]
    assert rem == ""

    ready2, rem2 = _extract_ready_sentences("சரிங்க சார், இப்போ ", is_first=True)
    assert ready2 == ["சரிங்க சார்,"]
    assert rem2 == "இப்போ "

    ready3, rem3 = _extract_ready_sentences(
        "மல்டி ஸ்பெஷாலிட்டி ஹாஸ்பிடல்ல இருந்து சாரா பேசுறேன். சொல்லுங்க",
        is_first=False,
    )
    assert ready3 == ["மல்டி ஸ்பெஷாலிட்டி ஹாஸ்பிடல்ல இருந்து சாரா பேசுறேன்."]
    assert rem3 == "சொல்லுங்க"


def test_indic_tiny_tts_compresses_long_internal_pauses_and_continuous_sentences() -> None:
    from app.services.webrtc_service import _extract_continuous_sentences

    sr = 24000
    t = np.arange(int(sr * 0.4), dtype=np.float32) / sr
    speech = (0.25 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    dead_gap = np.zeros(int(sr * 0.8), dtype=np.float32)
    combined = np.concatenate([speech, dead_gap, speech]).astype(np.float32)

    polished = IndicTinyTamilTTSService._compress_internal_pauses(combined, sr)
    assert polished.size / sr < 1.05
    assert polished.size / sr > 0.85

    r1, rem1 = _extract_continuous_sentences("வணக்கம், Rahul Hospital-ல இருந்து பேசுறேன், ", is_first=True)
    assert r1 == []
    assert "வணக்கம்" in rem1

    r2, rem2 = _extract_continuous_sentences("சரிங்க. Patient age என்னங்க? அடுத்தது", is_first=False)
    assert r2 == ["சரிங்க. Patient age என்னங்க?"]
    assert rem2 == "அடுத்தது"

    tts = IndicTinyTamilTTSService()
    slices = list(tts.synthesize_waveform_stream("வணக்கம், patient name என்னங்க?"))
    assert len(slices) >= 2
    total_samples = sum(s[0].size for s in slices)
    assert total_samples / 24000.0 > 0.8
    assert all(s[1] == 24000 for s in slices)


def test_tts_pronounces_all_numeric_formats_in_english_including_attached_and_phones() -> None:
    tts = IndicTinyTamilTTSService()

    # Tamil-attached numbers like 30வயசு, 108க்கு must be expanded in English (never dropped!)
    n1 = tts.normalize_clause("எனக்கு 30வயசு, 108க்கு கால் பண்ணணுமா?")
    assert "தர்ட்டி" in n1 and "ஒன் ஜீரோ எய்ட்" in n1
    assert not any(ch.isdigit() for ch in n1)

    # Spaced/hyphenated & +91 phone numbers default to crisp English digits
    n2_en = tts.normalize_clause("போன் நம்பர் +91 98765 43210.")
    assert "பிளஸ் நைன் ஒன்" in n2_en
    assert "நைன் எய்ட் செவன் சிக்ஸ் ஃபைவ்" in n2_en
    assert "ஃபோர் த்ரீ டூ ஒன் ஜீரோ" in n2_en

    # Default phone_lang="en" vs explicit phone_lang="ta"
    phone_en = tts.normalize_clause("Phone number 7010623482 correct-ஆ?")
    assert "செவன் ஜீரோ ஒன் ஜீரோ சிக்ஸ், டூ த்ரீ ஃபோர் எய்ட் டூ" in phone_en
    phone_ta = tts.normalize_clause("Phone number 7010623482 correct-ஆ?", phone_lang="ta")
    assert "ஏழு பூஜ்யம் ஒன்று பூஜ்யம் ஆறு, இரண்டு மூன்று நான்கு எட்டு இரண்டு" in phone_ta

    # Initialed names ('V. பானு', 'S. K. Rahul') must NOT split at initial '.' and pronounce crisp initial + pause
    init_clauses = tts.split_into_tts_clauses("சரிங்க, V. பானு தானே? உங்க age 28 தானே?")
    assert len(init_clauses) == 2
    assert "வீ, பானு" in init_clauses[0][0]
    assert "ட்வென்ட்டி எய்ட்" in init_clauses[1][0]
    assert "எஸ், கே, ராகுல்" in tts.normalize_clause("S. K. Rahul")

    # Comma-formatted numbers, times, decimals (intact across '.'), percentages, Tamil numerals -> ALL English!
    n3_clauses = tts.split_into_tts_clauses(
        "காலை 10:30 AM கட்டணம் ₹1,500, டெம்பரேச்சர் 98.6, 25% தள்ளுபடி, வயசு ௩௫."
    )
    assert any("நைன்ட்டி எய்ட் பாயிண்ட் சிக்ஸ்" in c for c, _, _ in n3_clauses)
    n3 = " ".join(c for c, _, _ in n3_clauses)
    assert "டென் தர்ட்டி, ஏ எம்" in n3
    assert "ஒன் தவுசண்ட் ஃபைவ் ஹண்ட்ரெட் ரூபீஸ்" in n3
    assert "நைன்ட்டி எய்ட் பாயிண்ட் சிக்ஸ்" in n3
    assert "ட்வென்ட்டி ஃபைவ் பர்சன்ட்" in n3
    assert "தர்ட்டி ஃபைவ்" in n3
    assert not any(ch.isdigit() for ch in n3)


def test_tts_curated_english_overrides_and_tamil_sandhi_suffix_fusion() -> None:
    tts = IndicTinyTamilTTSService()

    # Curated overrides + Tamil sandhi (புணர்ச்சி) suffix fusion:
    # 'update-க்கு' -> 'அப்டேட்டுக்கு', 'available-ஆ' -> 'அவைலபிளா', 'slow-ஆ' -> 'ஸ்லோவா', 'date-க்கு' -> 'டேட்டுக்கு'
    norm_a = tts.normalize_clause("சரிங்க, appointment update-க்கு உங்க 10 digit phone number சொல்றீங்களா?")
    assert "அப்பாயின்ட்மெண்ட் அப்டேட்டுக்கு" in norm_a
    assert "டென் டிஜிட் ஃபோன் நம்பர்" in norm_a

    norm_b = tts.normalize_clause(
        "Cancel பண்றதுக்கு பதிலா Friday date-க்கு reschedule பண்ணிக்கலாமா?"
    )
    assert "கேன்சல்" in norm_b
    assert "ஃப்ரைடே" in norm_b
    assert "டேட்டுக்கு" in norm_b
    assert "ரீஷெட்யூல்" in norm_b

    norm_c = tts.normalize_clause(
        "Sorry-ங்க, உங்க cancellation revoke ஆயிடுச்சு, available-ஆ இருக்கு, slow-ஆ 10 digits-உம் சொல்லுங்க, stomach pain."
    )
    assert "ஸாரிங்க" in norm_c
    assert "கேன்சலேஷன்" in norm_c
    assert "ரிவோக்" in norm_c
    assert "அவைலபிளா" in norm_c
    assert "ஸ்லோவா" in norm_c
    assert "டென் டிஜிட்ஸும்" in norm_c
    assert "ஸ்டமக்" in norm_c

    norm_d = tts.normalize_clause(
        "OK-ங்க, patient ராகுல்-க்கு December 15-ல இருந்து 2 days-குள்ள 108 ambulance-க்கு call பண்ணுங்க."
    )
    assert "ஓகேங்க" in norm_d
    assert "பேஷண்ட் ராகுலுக்கு" in norm_d
    assert "டிசம்பர் ஃபிஃப்டீன்ல" in norm_d
    assert "டூ டேஸுக்குள்ள" in norm_d
    assert "ஒன் ஜீரோ எய்ட் ஆம்புலன்ஸுக்கு" in norm_d


def test_tts_slower_pacing_and_tanglish_articulation_cushion() -> None:
    from app.config import Settings
    from app.services.tts_service import _effective_clause_length_scale

    # Verify code defaults (Female + Studio 8-step ODE + 0.85 speed) independent of live .env edits
    defaults = Settings(_env_file=None)
    assert defaults.tts_speaker_id == 0  # Female default
    assert defaults.tts_emotion_id == 1  # Studio 8-step ODE default
    assert defaults.tts_voice_speed == 0.85
    assert defaults.tts_length_scale >= 1.15
    assert Settings(_env_file=None, tts_voice_speed=1.25).tts_length_scale == 0.8
    assert Settings(_env_file=None, tts_voice_speed=0.75).tts_length_scale == 1.333

    # Tanglish-dense Tamil clauses get an extra pacing cushion over plain Tamil clauses
    plain_ls = _effective_clause_length_scale("வணக்கம் எப்படி இருக்கீங்க", 1.18)
    tanglish_ls = _effective_clause_length_scale("உங்க அப்பாயிண்ட்மென்ட்ட புது டேட்டுக்கு ரீஷெட்யூல் பண்ணிடலாமா", 1.18)
    assert plain_ls == 1.18
    assert tanglish_ls > plain_ls

    tts = IndicTinyTamilTTSService()
    sample = "உங்க அப்பாயிண்ட்மென்ட்ட புது டேட்டுக்கு ரீஷெட்யூல் பண்ணிடலாமா?"
    fast_res = tts.synthesize_wav(sample, length_scale=1.0)
    slow_res = tts.synthesize_wav(sample, length_scale=defaults.tts_length_scale)
    assert slow_res.duration_s > fast_res.duration_s
