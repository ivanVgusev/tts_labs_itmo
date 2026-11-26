import argparse
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from speechbrain.inference.vocoders import HIFIGAN
from TTS.config.shared_configs import BaseAudioConfig
from TTS.utils.audio import AudioProcessor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("wav_path")
    parser.add_argument("--output-dir", default="audio")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    audio_config = BaseAudioConfig(
        sample_rate=22050,
        fft_size=1024,
        win_length=1024,
        hop_length=256,
        num_mels=80,
        mel_fmin=0.0,
        mel_fmax=8000.0,
        spec_gain=1.0,
        log_func="np.log",
        signal_norm=False,
        do_trim_silence=False,
        preemphasis=0.0,
        ref_level_db=20,
        trim_db=60.0,
    )
    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ap = AudioProcessor.init_from_config(audio_config)
    wav, source_rate = sf.read(args.wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if source_rate != audio_config.sample_rate:
        divisor = math.gcd(source_rate, audio_config.sample_rate)
        wav = resample_poly(wav, audio_config.sample_rate // divisor, source_rate // divisor)
    wav = np.asarray(wav, dtype=np.float32)
    mel = ap.melspectrogram(wav)
    print(f"mel {mel.shape}, range [{mel.min():.2f}, {mel.max():.2f}]")

    hifi_gan = HIFIGAN.from_hparams(
        source="speechbrain/tts-hifigan-libritts-22050Hz",
        savedir=str(output_dir / "pretrained_vocoder"),
        run_opts={"device": device},
    )
    with torch.no_grad():
        vocoded = hifi_gan.decode_batch(torch.tensor(mel).to(device)).squeeze().cpu().numpy()

    ap.save_wav(wav, str(output_dir / "natural.wav"), sr=22050)
    ap.save_wav(vocoded, str(output_dir / "copysynth_hifigan.wav"), sr=22050)
    ap.save_wav(ap.inv_melspectrogram(mel), str(output_dir / "copysynth_griffinlim.wav"), sr=22050)


if __name__ == "__main__":
    main()
