# -*- coding: utf-8 -*-
"""
Live ASR (Vosk), 3-секундные отрезки + защита от повторов, ускорение и тайминги.

Показываем:
- t_proc: время инференса модели на чанк
- RTF: t_proc / CHUNK_DURATION (ниже 1.0 = в реальном времени)
- t_e2e: end-to-end от готовности чанка до печати
- avg: экспоненциальное скользящее среднее времени инференса

Зависимости (минимум):
pip install numpy sounddevice vosk
"""

import os
os.environ["TQDM_DISABLE"] = "1"

import sys
import time
import json
import queue
import threading
from typing import Optional, List

import numpy as np
import sounddevice as sd

# ===================== ПАРАМЕТРЫ =====================
RATE = 16000
CHANNELS = 1

CHUNK_DURATION = 3.0    # строго 3 секунды
OVERLAP        = 0.5    # небольшое перекрытие

BLOCKSIZE = int(RATE * 0.03)  # 30 мс блок захвата (20–40 мс ок)

# Энерго-VAD
VAD_ENERGY_THRESHOLD = 0.015   # подстрой в шуме 0.007–0.015
VAD_MIN_SPEECH_RATIO = 0.22

# Очередь/вывод
PROC_QUEUE_MAX = 2
PRINT_COOLDOWN = 0.6

# Путь к модели Vosk (папка с model.conf внутри)
MODEL_PATH = os.getenv("VOSK_MODEL_PATH", "models/vosk-model-small-ru-0.22")

# ===================== УТИЛИТЫ =====================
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
        if len(seq) < n:
            return seq
        out = []
        i = 0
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
            # Кладём (аудио, момент готовности чанка)
            processing_queue.put_latest((chunk, time.perf_counter()))

# Глобальные метрики для показа среднего времени
EMA_ALPHA = 0.3
ema_proc_time = None  # будет float в секундах

# ===================== БЭКЕНД ASR: Vosk =====================
class VoskWrapper:
    """
    Обёртка над vosk.KaldiRecognizer для распознавания ровно одного 3-секундного чанка.
    Создаём recognizer на каждый чанк (чтобы окна были независимы и работало перекрытие).
    """
    def __init__(self, model_path: str, rate: int):
        try:
            from vosk import Model, SetLogLevel
        except Exception as e:
            raise RuntimeError(
                "Не установлен пакет 'vosk'. Установите: pip install vosk"
            ) from e

        # Тише логирование Vosk
        try:
            SetLogLevel(-1)
        except Exception:
            pass

        if not os.path.isdir(model_path):
            raise FileNotFoundError(
                f"Не найдена папка модели Vosk по пути: {model_path}\n"
                f"Скачайте и распакуйте модель (например vosk-model-small-ru-0.22) и обновите MODEL_PATH."
            )

        self.rate = rate
        self._model = Model(model_path)

    def __call__(self, inputs):
        from vosk import KaldiRecognizer

        audio = inputs["array"]
        # Vosk ожидает 16-bit PCM, 16kHz, mono
        pcm16 = np.clip(audio, -1.0, 1.0)
        pcm16 = (pcm16 * 32767.0).astype(np.int16, copy=False)
        raw = pcm16.tobytes()

        rec = KaldiRecognizer(self._model, self.rate)
        # Для слов с таймкодами (не печатаем, но можно хранить)
        try:
            rec.SetWords(True)
        except Exception:
            pass

        # Кормим весь чанк сразу
        try:
            rec.AcceptWaveform(raw)
            out = rec.FinalResult()
        except Exception:
            # fallback
            out = rec.Result()

        try:
            j = json.loads(out)
        except Exception:
            j = {"text": ""}

        text = (j.get("text") or "").strip()
        return {"text": text}

def load_asr():
    print("ASR backend: Vosk")
    return VoskWrapper(MODEL_PATH, RATE)

# ===================== РАБОЧИЙ ПОТОК ASR =====================
def asr_worker(proc_q: LatestQueue, asr):
    global ema_proc_time
    last_text = ""
    last_print_ts = 0.0
    seq = 0

    while True:
        try:
            audio_item = proc_q.get(timeout=1.0)
        except queue.Empty:
            continue

        # распаковываем (chunk, t_ready)
        if isinstance(audio_item, tuple):
            audio_chunk, t_ready = audio_item
        else:
            audio_chunk, t_ready = audio_item, time.perf_counter()

        try:
            t0 = time.perf_counter()
            result = asr({"array": audio_chunk, "sampling_rate": RATE})
            t1 = time.perf_counter()

            text = (result.get("text") or "").strip()
            if not text:
                continue

            # пост-фильтр повторов
            clean = squash_repeats(text)

            now = time.perf_counter()
            if similar(clean, last_text) and (now - last_print_ts) < PRINT_COOLDOWN:
                continue

            # метрики
            proc_time = t1 - t0               # чистое время инференса
            e2e_time = now - t_ready          # от готовности чанка до вывода
            rtf = proc_time / CHUNK_DURATION  # real-time factor
            ema_proc_time = proc_time if ema_proc_time is None else (
                EMA_ALPHA * proc_time + (1 - EMA_ALPHA) * ema_proc_time
            )

            seq += 1
            last_text = clean
            last_print_ts = now

            print(
                f"\n#{seq} ▶ Распознано (3с): {clean}\n"
                f"   t_proc={proc_time:.3f}s | RTF={rtf:.2f} | t_e2e={e2e_time:.3f}s | avg={ema_proc_time:.3f}s\n"
            )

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

# ===================== MAIN =====================
def main():
    device = choose_device()

    global audio_buffer
    audio_buffer = AudioBuffer(RATE)

    proc_q = LatestQueue(maxsize=PROC_QUEUE_MAX)
    asr = load_asr()

    threading.Thread(target=asr_worker, args=(proc_q, asr), daemon=True).start()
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
    except Exception as e:
        print(f"\nАудио-ошибка: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
