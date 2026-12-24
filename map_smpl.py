"""Export one trusted SONIC or AMASS clip as world-space H-prime targets."""
import argparse
import json
from pathlib import Path

import joblib

from calibration.smpl import convert, load_rest, read_motion
from calibration.preview import render
from fetch_smpl import REST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Scaler made with calibrate.py --smpl")
    parser.add_argument("--rest", type=Path, default=REST)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--positions", choices=("auto", "fk", "stored"), default="auto")
    parser.add_argument("--preview", action="store_true", help="Also save a standalone HTML comparison")
    args = parser.parse_args()
    output = args.output_dir / (args.input.stem + ".pkl")
    html = output.with_suffix(".html")
    try:
        if output.exists() or (args.preview and html.exists()):
            parser.error("Output already exists. Choose a different --output-dir")
        config = json.loads(args.config.read_text())
        result, source, mode = convert(read_motion(args.input), load_rest(args.rest), config, args.positions)
        page = render(result, source, mode) if args.preview else None
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            joblib.dump(result, stream)
        if page:
            with html.open("x", encoding="utf-8") as stream:
                stream.write(page)
            print(html)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    print(f"{result['robot_type']}  {mode}  {len(result['global_translation'])} frames  {result['fps']:g} Hz  {output}")


if __name__ == "__main__":
    main()
