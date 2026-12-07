"""RAM-only microphone envelope monitor for typing-pressure estimation."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque

import numpy as np

from app.schemas import AudioEnvelopeFrame

logger = logging.getLogger(__name__)

_EPS = 1e-9


class AudioPressureMonitor:
    """
    Captures short-window RMS dB, peak dB, and spectral flux in RAM.
    Raw audio samples are never persisted or transmitted.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        block_size: int = 320,
        retention_seconds: float = 120.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.retention_seconds = retention_seconds
        max_frames = max(int((sample_rate / max(block_size, 1)) * retention_seconds), 500)
        self._frames: deque[AudioEnvelopeFrame] = deque(maxlen=max_frames)
        self._lock = threading.Lock()
        self._prev_spectrum: np.ndarray | None = None
        self._stream: object | None = None
        self.enabled: bool = False
        self.last_error: str | None = None

    def process_audio_frame(
        self,
        pcm_samples: np.ndarray,
        timestamp: float | None = None,
    ) -> AudioEnvelopeFrame:
        """Compute envelope metrics from a 1D or 2D PCM float array without storing raw audio."""
        ts = timestamp if timestamp is not None else time.time()
        mono = np.asarray(pcm_samples, dtype=np.float32)
        if mono.ndim > 1:
            mono = np.mean(mono, axis=1)
        if mono.size == 0:
            frame = AudioEnvelopeFrame(timestamp=ts, rms_db=-90.0, peak_db=-90.0, spectral_flux=0.0)
        else:
            rms = float(np.sqrt(np.mean(np.square(mono)) + _EPS))
            peak = float(np.max(np.abs(mono)) + _EPS)
            rms_db = float(np.clip(20.0 * np.log10(rms), -120.0, 20.0))
            peak_db = float(np.clip(20.0 * np.log10(peak), -120.0, 20.0))

            windowed = mono * np.hanning(mono.size).astype(np.float32)
            spectrum = np.abs(np.fft.rfft(windowed))
            norm = float(np.sum(spectrum) + _EPS)
            spectrum = spectrum / norm

            if self._prev_spectrum is not None and self._prev_spectrum.shape == spectrum.shape:
                flux = float(np.sum(np.maximum(spectrum - self._prev_spectrum, 0.0)))
            else:
                flux = 0.0
            self._prev_spectrum = spectrum

            frame = AudioEnvelopeFrame(
                timestamp=ts,
                rms_db=rms_db,
                peak_db=peak_db,
                spectral_flux=max(0.0, flux),
            )

        with self._lock:
            self._frames.append(frame)
        return frame

    def start(self) -> bool:
        """Start the non-blocking microphone stream if an audio input device is available."""
        if self._stream is not None:
            return self.enabled
        try:
            import sounddevice as sd

            def _callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
                del frames, time_info, status
                self.process_audio_frame(indata, timestamp=time.time())

            stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=1,
                dtype="float32",
                callback=_callback,
            )
            stream.start()
            self._stream = stream
            self.enabled = True
            self.last_error = None
            return True
        except Exception as exc:
            logger.warning("Audio pressure monitor unavailable; continuing without mic: %s", exc)
            self._stream = None
            self.enabled = False
            self.last_error = str(exc)
            return False

    def stop(self) -> None:
        """Stop the microphone stream and clear transient spectral state."""
        stream = self._stream
        self._stream = None
        self.enabled = False
        self._prev_spectrum = None
        if stream is not None:
            try:
                stream.stop()  # type: ignore[attr-defined]
                stream.close()  # type: ignore[attr-defined]
            except Exception as exc:
                logger.debug("Error stopping audio stream: %s", exc)

    def get_frames(self, start_ts: float | None = None, end_ts: float | None = None) -> list[AudioEnvelopeFrame]:
        """Return a snapshot of envelope frames within [start_ts, end_ts]."""
        with self._lock:
            frames = list(self._frames)
        if start_ts is not None:
            frames = [f for f in frames if f.timestamp >= start_ts]
        if end_ts is not None:
            frames = [f for f in frames if f.timestamp <= end_ts]
        return frames

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
            self._prev_spectrum = None
