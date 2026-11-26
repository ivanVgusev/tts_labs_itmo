import argparse

import gradio as gr

from tts_pipeline import SAMPLE_RATE, TTSPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    pipeline = TTSPipeline(args.run_dir, args.device)

    def synthesize(text: str):
        wav, timings = pipeline(text)
        if not len(wav):
            return None, "Введите текст"
        return (SAMPLE_RATE, wav), timings.report()

    demo = gr.Interface(
        fn=synthesize,
        inputs=gr.Textbox(label="Текст"),
        outputs=[gr.Audio(label="Аудио"), gr.Textbox(label="Время")],
        title="Синтез речи",
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
