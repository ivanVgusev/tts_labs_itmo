"""Load the phoneme vocabulary independently of Coqpit's config.json handling."""

import json
from pathlib import Path

from TTS.tts.configs.shared_configs import CharactersConfig

DEFAULT_CHARACTERS_PATH = Path(__file__).with_name("characters.json")


def load_characters(run_dir: Path) -> CharactersConfig:
    """Use a run's vocabulary, or the shipped vocabulary for older runs."""
    run_path = run_dir / "characters.json"
    path = run_path if run_path.is_file() else DEFAULT_CHARACTERS_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("characters"), list) or not data["characters"]:
        raise ValueError(f"Invalid phoneme vocabulary in {path}")
    return CharactersConfig(**data)


def save_characters(run_dir: Path, config: CharactersConfig, phones: list[str]) -> None:
    """Save the exact training vocabulary next to the run's config.json."""
    data = config.to_dict()
    data["characters"] = phones
    (run_dir / "characters.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
