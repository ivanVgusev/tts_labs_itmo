import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


LAB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = LAB_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from labs.lab1_text.text_normalizer import TextNormalizer
from labs.lab2_pauses.pause_predictor import PausePredictor
from labs.lab3_g2p.g2p import G2P, build_lexicon, load_tokens
from labs.lab4_acoustic.character_config import load_characters


SIL = "<SIL>"
SAMPLE_RATE = 22050
VOCODER_SOURCE = "speechbrain/tts-hifigan-libritts-22050Hz"


@dataclass
class Timings:
    stages: dict[str, float] = field(default_factory=dict)
    audio_seconds: float = 0.0

    @property
    def total(self) -> float:
        return sum(self.stages.values())

    @property
    def rtf(self) -> float:
        return self.total / self.audio_seconds if self.audio_seconds else float("inf")

    def report(self) -> str:
        lines = [f"{name}: {seconds:.2f} s" for name, seconds in self.stages.items()]
        lines.append(f"total: {self.total:.2f} s")
        lines.append(f"RTF: {self.rtf:.3f}")
        return "\n".join(lines)


def lookup_key(word: str) -> str:
    word = unicodedata.normalize("NFC", word).lower()
    return "".join(char for char in unicodedata.normalize("NFD", word) if char != "́")


class TTSPipeline:
    def __init__(self, run_dir: str | Path, device: str = "cuda") -> None:
        import torch
        from speechbrain.inference.vocoders import HIFIGAN
        from TTS.config import load_config
        from TTS.tts.models.forward_tts import ForwardTTS
        from TTS.tts.utils.text.tokenizer import TTSTokenizer
        from TTS.utils.audio import AudioProcessor

        self.device = device if device == "cpu" or torch.cuda.is_available() else "cpu"
        run_dir = Path(run_dir)
        config_path = next(run_dir.rglob("config.json"))
        checkpoint = config_path.parent / "best_model.pth"
        if not checkpoint.is_file():
            checkpoint = sorted(run_dir.rglob("best_model*.pth"))[-1]

        config = load_config(str(config_path))
        config.characters = load_characters(config_path.parent)

        self.ap = AudioProcessor.init_from_config(config)
        self.tokenizer, self.config = TTSTokenizer.init_from_config(config)
        self.model = ForwardTTS(self.config, self.ap, self.tokenizer, speaker_manager=None)
        state = torch.load(str(checkpoint), map_location="cpu")["model"]
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)

        self.vocoder = HIFIGAN.from_hparams(
            source=VOCODER_SOURCE,
            savedir=str(run_dir / "pretrained_vocoder"),
            run_opts={"device": self.device},
        )
        self.phone_set = set(self.config.characters.characters)

        self.normalizer = TextNormalizer()
        pause_data = pd.read_csv(PROJECT_ROOT / "data" / "RUSLAN_pause_metadata.csv", sep="|")
        self.pause_predictor = PausePredictor().fit(pause_data[pause_data["set"] == "train"])
        tokens = load_tokens()
        self.g2p = G2P(build_lexicon(tokens[tokens["set"] == "train"]))

    def normalize(self, text: str) -> str:
        return self.normalizer.normalize(text)

    def tokenize(self, text: str) -> list[str]:
        return re.findall(r"[А-Яа-яЁё]+[^\w\s]*", text)

    def insert_pauses(self, tokens: list[str]) -> list[str]:
        pauses, _ = self.pause_predictor.predict(tokens)
        result = []
        for token, pause in zip(tokens, pauses):
            result.append(token)
            if pause:
                result.append(SIL)
        return result

    def to_phones(self, tokens: list[str]) -> list[str]:
        words = []
        for token in tokens:
            if token == SIL:
                words.append(SIL)
                continue
            match = re.search(r"[А-Яа-яЁё]+", token)
            if match:
                words.append(lookup_key(match.group()))
        return [phone for word in self.g2p.transcribe(words) for phone in word]

    def mel(self, phones: list[str]) -> np.ndarray:
        import torch

        unknown = set(phones) - self.phone_set
        if unknown:
            raise ValueError(f"Unknown phones: {sorted(unknown)}")
        try:
            with torch.no_grad():
                output = self.model.synthesize(" ".join(phones), self.config, use_griffin_lim=False)
            return output["outputs"]["model_outputs"][0].detach().cpu().numpy().T
        except RuntimeError as error:
            if "PositionalEncoding is limited to" not in str(error) or len(phones) < 2:
                raise
            split_at = self._split_phones(phones)
            left = self.mel(phones[:split_at])
            right = self.mel(phones[split_at:])
            return np.concatenate([left, right], axis=1)

    @staticmethod
    def _split_phones(phones: list[str]) -> int:
        middle = len(phones) // 2
        pauses = [index + 1 for index, phone in enumerate(phones) if phone == SIL]
        if pauses:
            return min(pauses, key=lambda index: abs(index - middle))
        return middle

    def vocode(self, mel: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            wav = self.vocoder.decode_batch(torch.tensor(mel).to(self.device))
        return wav.squeeze().cpu().numpy()

    def __call__(self, text: str) -> tuple[np.ndarray, Timings]:
        timings = Timings()

        def run(name, function, *args):
            start = time.perf_counter()
            result = function(*args)
            timings.stages[name] = time.perf_counter() - start
            return result

        text = unicodedata.normalize("NFC", str(text or ""))
        if not text.strip():
            return np.zeros(0, dtype=np.float32), timings

        normalized = run("normalize", self.normalize, text)
        tokens = run("tokenize", self.tokenize, normalized)
        if not tokens:
            return np.zeros(0, dtype=np.float32), timings
        tokens = run("pauses", self.insert_pauses, tokens)
        phones = run("g2p", self.to_phones, tokens)
        if not phones:
            return np.zeros(0, dtype=np.float32), timings
        mel = run("acoustic", self.mel, phones)
        wav = run("vocoder", self.vocode, mel)
        timings.audio_seconds = len(wav) / SAMPLE_RATE
        return wav, timings

    def save(self, wav: np.ndarray, path: str | Path) -> None:
        self.ap.save_wav(wav, str(path), sr=SAMPLE_RATE)
