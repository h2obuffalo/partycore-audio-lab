from __future__ import annotations

import argparse

from .analyse_track import analyse_track
from .annotations import merge_human_labels
from .batch_analyse import batch_analyse


def build_parser() -> argparse.ArgumentParser:
    """partycore-audio"""
    parser = argparse.ArgumentParser(prog="partycore-audio")
    sub = parser.add_subparsers(dest="command", required=True)

    analyse = sub.add_parser("analyse", help="Analyse one audio file")
    analyse.add_argument("audio_file")
    analyse.add_argument("--out", default="outputs")
    analyse.add_argument("--window-sec", type=float, default=4.0)
    analyse.add_argument("--hop-sec", type=float, default=2.0)
    analyse.add_argument("--sr", type=int, default=22050)
    analyse.add_argument("--no-plots", action="store_true")

    batch = sub.add_parser("batch", help="Analyse all supported audio files under a folder")
    batch.add_argument("audio_root")
    batch.add_argument("--out", default="outputs")
    batch.add_argument("--window-sec", type=float, default=4.0)
    batch.add_argument("--hop-sec", type=float, default=2.0)
    batch.add_argument("--sr", type=int, default=22050)
    batch.add_argument("--no-plots", action="store_true")

    merge = sub.add_parser("merge-human", help="Merge human annotation CSV into a timeline JSON")
    merge.add_argument("timeline_json")
    merge.add_argument("annotation_csv")
    merge.add_argument("--out")
    return parser


def main(argv: list[str] | None = None) -> int:
    """analyse"""
    args = build_parser().parse_args(argv)
    if args.command == "analyse":
        timeline = analyse_track(
            args.audio_file,
            out_root=args.out,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            sr=args.sr,
            make_plots=not args.no_plots,
        )
        print(timeline)
        return 0
    if args.command == "batch":
        outputs = batch_analyse(
            args.audio_root,
            out_root=args.out,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            sr=args.sr,
            make_plots=not args.no_plots,
        )
        for path in outputs:
            print(path)
        return 0
    if args.command == "merge-human":
        print(merge_human_labels(args.timeline_json, args.annotation_csv, args.out))
        return 0
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
