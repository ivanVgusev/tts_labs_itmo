import argparse
from pathlib import Path

import pandas as pd

from tts_pipeline import TTSPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="audio")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = TTSPipeline(args.run_dir, args.device)
    texts = pd.read_csv(Path(__file__).parent / "data" / "evaluation_text.csv", sep="|")
    timing_rows = []

    for row in texts.itertuples(index=False):
        wav, timings = pipeline(row.text)
        pipeline.save(wav, output_dir / f"{row.id}.wav")
        timing_rows.append({"id": row.id, **timings.stages,
                            "total": timings.total,
                            "audio_seconds": timings.audio_seconds,
                            "rtf": timings.rtf})
        print(row.id)
        print(timings.report())

    pd.DataFrame(timing_rows).to_csv(output_dir / "timings.csv", index=False)


if __name__ == "__main__":
    main()
