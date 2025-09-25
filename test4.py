# -*- coding: utf-8 -*-
"""
Live ASR (Whisper), 3-секундные отрезки + большее перекрытие + онлайн-правка полного текста.

Что нового:
- Большее перекрытие: OVERLAP = 1.0 c (регулируй 0.7–1.2).
- TokenTranscriptAggregator: собирает общий текст, аккуратно "переписывая" хвост на стыках чанков.
- Выводим весь актуальный текст на экран, без записи в файл.

Зависимости (минимум):
pip install numpy sounddevice torch transformers accelerate tokenizers sentencepiece protobuf
# Рекомендуется для CPU:
pip install faster-whisper
"""

import os
os.environ["TQDM_DISABLE"] = "1"

import sys
import time
import re
import queue
import threading
from typing import Optional, List

import numpy as np
import sounddevice as sd
import torch

# ===================== ПАРАМЕТРЫ =====================
RATE = 16000
CHANNELS = 1

CHUNK_DURATION = 3.0     # строго 3 секунды
OVERLAP        = 1.0     # БОЛЬШЕ перекрытие для автоисправлений (0.7–1.2 норм)

BLOCKSIZE = int(RATE * 0.03)  # 30 мс блок захвата (20–40 мс ок)

# Энерго-VAD (крутите при шуме)
VAD_ENERGY_THRESHOLD = 0.015
VAD_MIN_SPEECH_RATIO = 0.22

# Очередь/вывод
PROC_QUEUE_MAX = 2
PRINT_COOLDOWN = 0.6

# Модель (HF id или локальный путь)
MODEL_PATH = "AlanRobotics/whisper-tiny-ru"  # быстро на CPU; для точности на GPU попробуйте small-ru

# ===================== УТИЛИТЫ =====================
def guess_base_id(model_id: str) -> str:
    m = model_id.lower()
    if "tiny" in m:   return "openai/whisper-tiny"
    if "base" in m:   return "openai/whisper-base"
    if "small" in m:  return "openai/whisper-small"
    if "medium" in m: return "openai/whisper-medium"
    if "large" in m:  return "openai/whisper-large-v3"
    return "openai/whisper-tiny"

def energy_vad_mask(x: np.ndarray, thr: float):
    return np.abs(x) > thr

def is_speech(x: np.ndarray) -> bool:
    if x.size == 0:
        return False
    return np.mean(energy_vad_mask(x, VAD_ENERGY_THRESHOLD)) >= VAD_MIN_SPEECH_RATIO

def similar(a: str, b: str) -> bool:
    if not a or not b:
        return False
    a1, b1 = a.strip().lower(), b.strip().lower()
    if a1 == b1:
        return True
    if a1 in b1 or b1 in a1:
        la, lb = len(a1), len(b1)
        return abs(la - lb) / max(1, max(la, lb)) < 0.25
    return False

def squash_repeats(text: str, max_word_repeat: int = 3, max_phrase_repeat: int = 2) -> str:
    """Схлопывает повторяющиеся слова/короткие фразы."""
    if not text:
        return text
    words = text.split()
    if not words:
        return text
    comp: List[str] = []
    rep = 0
    last = None
    for w in words:
        wl = w.lower()
        if last is not None and wl == last:
            rep += 1
            if rep < max_word_repeat:
                comp.append(w)
        else:
            rep = 0
            comp.append(w)
            last = wl
    text = " ".join(comp)

    def collapse_phrase(seq: List[str], n: int, max_rep: int) -> List[str]:
        if len(seq) < n: return seq
        out, i = [], 0
        while i < len(seq):
            out.extend(seq[i:i+n])
            reps = 0
            while i + (reps+1)*n < len(seq) and seq[i:i+n] == seq[i+(reps+1)*n:i+(reps+2)*n]:
                reps += 1
            if reps > 0:
                reps_keep = min(reps, max_rep-1)
                for _ in range(reps_keep):
                    out.extend(seq[i:i+n])
            i += (reps + 1) * n
        return out

    words = text.split()
    words = collapse_phrase(words, 2, max_phrase_repeat)
    words = collapse_phrase(words, 3, max_phrase_repeat)
    return " ".join(words)

# ===================== НАКОПИТЕЛЬ С КОРРЕКЦИЯМИ =====================
class TokenTranscriptAggregator:
    """
    Накапливает общий текст токенами и корректирует хвост на стыках чанков.
    - Токенизация на слова и пунктуацию.
    - Ищем максимально длинное совпадение "суффикс(текущий) == префикс(новый)" по нормализованным токенам.
    - Если найдено >= MIN_OVERLAP_TOKENS — перезаписываем хвост и добавляем оставшиеся токены нового чанка.
    - Иначе — просто дописываем новый чанк.
    """
    WORD_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)

    def __init__(self, min_overlap_tokens: int = 2, max_overlap_tokens: int = 60):
        self.min_ol = min_overlap_tokens
        self.max_ol = max_overlap_tokens
        self.tokens: List[str] = []
        self.lock = threading.Lock()

    @staticmethod
    def tokenize(s: str) -> List[str]:
        # примитивная токенизация: слова (включая кириллицу) и одиночные знаки препинания
        return TokenTranscriptAggregator.WORD_RE.findall(s)

    @staticmethod
    def norm_token(t: str) -> str:
        return t.lower()

    @staticmethod
    def detokenize(tokens: List[str]) -> str:
        # простая склейка: пробелы между словами, без пробела перед .,!?:;)
        out = []
        for i, tok in enumerate(tokens):
            if i == 0:
                out.append(tok)
                continue
            prev = tokens[i-1]
            if tok in ".,!?:;)]}»" or prev in "([«":
                # без пробела перед пунктуацией и после открывающих скобок/кавычек
                out.append(tok)
            else:
                out.append(" " + tok)
        return "".join(out)

    def _find_overlap_len(self, tail_norm: List[str], new_norm: List[str]) -> int:
        max_k = min(self.max_ol, len(tail_norm), len(new_norm))
        for k in range(max_k, self.min_ol - 1, -1):
            if tail_norm[-k:] == new_norm[:k]:
                return k
        return 0

    def append(self, new_text: str) -> str:
        toks = self.tokenize(new_text.strip())
        if not toks:
            return ""
        # нормализованные токены для поиска совпадения
        new_norm = [self.norm_token(t) for t in toks]

        with self.lock:
            if not self.tokens:
                self.tokens = toks[:]
                return self.detokenize(self.tokens)

            # берём хвост текущего текста для сравнения
            tail = self.tokens[-self.max_ol:] if len(self.tokens) > self.max_ol else self.tokens[:]
            tail_norm = [self.norm_token(t) for t in tail]

            k = self._find_overlap_len(tail_norm, new_norm)
            if k >= self.min_ol:
                # сшиваем: перезаписываем хвост (ровно k токенов с конца всего текста)
                # найдём реальную позицию в полном массиве
                cut_pos = len(self.tokens) - k
                if cut_pos < 0: cut_pos = 0
                # заменяем совпавшую часть на новую версию начала + добавляем остальное
                self.tokens = self.tokens[:cut_pos] + toks
            else:
                # нет надёжного совпадения — дописываем как есть, но мягко: проверим пробел
                # добавляем разделительный пробел, если нужно
                if self.tokens and self.tokens[-1] not in "([«" and toks[0] not in ".,!?:;)]}»":
                    self.tokens.append(" ")
                self.tokens.extend(toks)

            return self.detokenize(self.tokens)

    def get_text(self) -> str:
        with self.lock:
            return self.detokenize(self.tokens)

# ===================== АУДИО БУФЕР =====================
class AudioBuffer:
    def __init__(self, rate: int):
        self.rate = rate
        self.buffer = np.empty(0, dtype=np.float32)
        self.lock = threading.Lock()
        self.data_event = threading.Event()

    def add(self, indata: np.ndarray):
        mono = indata[:, 0].astype(np.float32, copy=False)
        with self.lock:
            self.buffer = np.concatenate((self.buffer, mono))
            # не копим >10 сек
            max_len = self.rate * 10
            if self.buffer.size > max_len:
                self.buffer = self.buffer[-max_len:]
            self.data_event.set()

    def wait_for(self, required_samples: int):
        while True:
            with self.lock:
                if self.buffer.size >= required_samples:
                    return
            self.data_event.wait(timeout=0.1)
            self.data_event.clear()

    def pop_chunk(self, duration_s: float, overlap_s: float) -> Optional[np.ndarray]:
        chunk_size = int(duration_s * self.rate)
        overlap_size = int(overlap_s * self.rate)
        with self.lock:
            if self.buffer.size < chunk_size:
                return None
            chunk = self.buffer[:chunk_size].copy()
            self.buffer = self.buffer[chunk_size - overlap_size:]
            return chunk

# ===================== ПОТОКИ =====================
def audio_callback(indata, frames, t, status):
    if status:
        print(f"[audio] {status}", file=sys.stderr)
    global audio_buffer
    audio_buffer.add(indata)

class LatestQueue:
    """Очередь, хранящая только последние элементы (без накопления задержки)."""
    def __init__(self, maxsize=1):
        self.q = queue.Queue(maxsize=maxsize)
        self.lock = threading.Lock()

    def put_latest(self, item):
        with self.lock:
            while True:
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    break
            self.q.put_nowait(item)

    def get(self, timeout=None):
        return self.q.get(timeout=timeout)

def monitor_buffer(audio_buffer: AudioBuffer, processing_queue: "LatestQueue"):
    chunk_samples = int(CHUNK_DURATION * RATE)
    while True:
        audio_buffer.wait_for(chunk_samples)
        chunk = audio_buffer.pop_chunk(CHUNK_DURATION, OVERLAP)
        if chunk is not None and is_speech(chunk):
            processing_queue.put_latest(chunk)

def clear_screen():
    # мягкая очистка экрана (Windows/Linux/macOS)
    os.system('cls' if os.name == 'nt' else 'clear')

def asr_worker(proc_q: LatestQueue, asr, aggregator: TokenTranscriptAggregator):
    last_text = ""
    last_print_ts = 0.0
    while True:
        try:
            audio_chunk = proc_q.get(timeout=1.0)
        except queue.Empty:
            continue

        try:
            result = asr({"array": audio_chunk, "sampling_rate": RATE})
            text = (result.get("text") or "").strip()
            if not text:
                continue

            # пост-фильтр повторов
            clean = squash_repeats(text)

            now = time.perf_counter()
            if similar(clean, last_text) and (now - last_print_ts) < PRINT_COOLDOWN:
                continue

            # агрегируем и получаем ВЕСЬ актуальный текст
            full_text = aggregator.append(clean)

            last_text = clean
            last_print_ts = now

            # Печатаем итог: очищаем экран и рендерим полный текст
            clear_screen()
            print("=== ПОЛНЫЙ ТЕКСТ (онлайн) ===\n")
            print(full_text)
            print("\n— перекрытие:", OVERLAP, "сек | окно:", CHUNK_DURATION, "сек")

        except Exception as e:
            print(f"[asr] Ошибка обработки: {e}", file=sys.stderr)

# ===================== УСТРОЙСТВА =====================
def list_devices():
    print("Доступные устройства для записи:")
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) > 0:
            print(f"{i}: {dev['name']}")

def choose_device():
    list_devices()
    try:
        device = int(input("Введите номер микрофона: "))
        return device
    except Exception:
        print("Некорректный ввод, использую устройство по умолчанию.")
        return None

# ===================== БЭКЕНДЫ ASR =====================
class FasterWhisperWrapper:
    """Быстрый бэкенд через faster-whisper с защитами от «болтовни» на тишине."""
    def __init__(self, model_path: str):
        from faster_whisper import WhisperModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            compute_type = "float16"
            cpu_threads = None
        else:
            compute_type = "int8"  # очень быстро на CPU
            cpu_threads = max(1, (os.cpu_count() or 4) - 1)

        self.model = WhisperModel(
            model_path,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads
        )

    def __call__(self, inputs):
        audio = inputs["array"]
        segments, info = self.model.transcribe(
            audio,
            language="ru",
            task="transcribe",
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=150),
            condition_on_previous_text=False,
            beam_size=1,
            temperature=0.0,
            without_timestamps=True,
            # Анти-болтовня:
            no_speech_threshold=0.6,
            log_prob_threshold=-0.5,
            compression_ratio_threshold=2.4,
        )
        text = "".join(seg.text for seg in segments).strip()
        return {"text": text}

def build_transformers_pipeline(model_path: str):
    from transformers import pipeline, AutoTokenizer, AutoFeatureExtractor
    device = 0 if torch.cuda.is_available() else -1
    dtype  = torch.float16 if device == 0 else torch.float32

    # CPU: ограничим потоки → стабильнее и часто быстрее
    if device == -1:
        try:
            torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
            torch.set_num_interop_threads(1)
        except Exception:
            pass

    base_id = guess_base_id(model_path)
    tokenizer = AutoTokenizer.from_pretrained(base_id, use_fast=False)
    feature_extractor = AutoFeatureExtractor.from_pretrained(base_id)

    asr = pipeline(
        task="automatic-speech-recognition",
        model=model_path,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        device=device,
        dtype=dtype,
        return_timestamps=False,
        # без внутреннего chunk_length_s — у нас ровно 3с куски
    )

    # Фикс языка/задачи через forced_decoder_ids
    try:
        forced_ids = tokenizer.get_decoder_prompt_ids(language="ru", task="transcribe")
    except TypeError:
        forced_ids = tokenizer.get_decoder_prompt_ids(language="russian", task="transcribe")
    except Exception:
        forced_ids = None
    if forced_ids:
        gc = asr.model.generation_config
        gc.forced_decoder_ids = forced_ids
        if hasattr(gc, "language"): gc.language = None
        if hasattr(gc, "task"): gc.task = None
        if hasattr(gc, "is_multilingual"): gc.is_multilingual = True

    # Ограничения генерации → короче и стабильнее, меньше повторов
    gc = asr.model.generation_config
    if hasattr(gc, "max_new_tokens"): gc.max_new_tokens = 64
    if hasattr(gc, "num_beams"): gc.num_beams = 1
    if hasattr(gc, "do_sample"): gc.do_sample = False
    if hasattr(gc, "temperature"): gc.temperature = 0.0
    if hasattr(gc, "length_penalty"): gc.length_penalty = 0.8
    if hasattr(gc, "no_repeat_ngram_size"): gc.no_repeat_ngram_size = 3
    if hasattr(gc, "early_stopping"): gc.early_stopping = True

    # Прогрев
    warm = np.zeros(int(RATE * 0.5), dtype=np.float32)
    _ = asr({"array": warm, "sampling_rate": RATE})
    return asr

def load_asr():
    # Предпочтительно faster-whisper для CPU
    try:
        import faster_whisper  # noqa: F401
        print("ASR backend: faster-whisper")
        return FasterWhisperWrapper(MODEL_PATH)
    except Exception:
        print("ASR backend: transformers")
        return build_transformers_pipeline(MODEL_PATH)

# ===================== MAIN =====================
def main():
    device = choose_device()

    global audio_buffer
    audio_buffer = AudioBuffer(RATE)

    # общий "живой" транскрипт с автоисправлением хвоста
    aggregator = TokenTranscriptAggregator(min_overlap_tokens=2, max_overlap_tokens=80)

    proc_q = LatestQueue(maxsize=PROC_QUEUE_MAX)
    asr = load_asr()

    threading.Thread(target=asr_worker, args=(proc_q, asr, aggregator), daemon=True).start()
    threading.Thread(target=monitor_buffer, args=(audio_buffer, proc_q), daemon=True).start()

    print("\nНачало записи... Нажмите Ctrl+C для остановки")
    try:
        with sd.InputStream(
            samplerate=RATE,
            channels=CHANNELS,
            dtype="float32",
            blocksize=BLOCKSIZE,
            latency="low",
            callback=audio_callback,
            device=device
        ):
            while True:
                time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nЗавершение записи...")
        print("\n=== Финальный текст ===\n")
        print(aggregator.get_text())
    except Exception as e:
        print(f"\nАудио-ошибка: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
