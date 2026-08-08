"""Command-line interface for face_filter."""

import argparse

from face_filter.config import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_REP_MAX,
    DEFAULT_THRESHOLD,
    DEFAULT_THUMB_MAX,
)
from face_filter.filter import run_filter
from face_filter.scan import run_scan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="face-filter",
        description="Scan a photo tree for faces, then filter photos by person.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan_parser = subparsers.add_parser(
        "scan", help="Detect and cluster faces across a photo tree.")
    scan_parser.add_argument("--source", required=True, help="Root directory of photos to scan.")
    scan_parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR,
                              help=f"Directory to store scan results (default: {DEFAULT_OUTPUT_DIR}).")
    scan_parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                              help=f"Cosine similarity threshold for matching a face to an "
                                   f"existing person (default: {DEFAULT_THRESHOLD}).")
    scan_parser.add_argument("--rep-max", type=int, default=DEFAULT_REP_MAX,
                              help=f"Max representative embeddings kept per person (default: {DEFAULT_REP_MAX}).")
    scan_parser.add_argument("--thumb-max", type=int, default=DEFAULT_THUMB_MAX,
                              help=f"Max thumbnail images saved per person (default: {DEFAULT_THUMB_MAX}).")

    filter_parser = subparsers.add_parser(
        "filter", help="Copy photos containing the given people to a destination folder.")
    filter_parser.add_argument("--names", required=True, nargs="+",
                                help="One or more person names, matching discovered_faces subfolder names.")
    filter_parser.add_argument("--dest", required=True, help="Destination directory for matching photos.")
    filter_parser.add_argument("--results", default=DEFAULT_OUTPUT_DIR,
                                help=f"Directory containing scan results (default: {DEFAULT_OUTPUT_DIR}).")

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "scan":
        run_scan(
            source=args.source,
            output=args.output,
            threshold=args.threshold,
            rep_max=args.rep_max,
            thumb_max=args.thumb_max,
        )
    elif args.command == "filter":
        run_filter(names=args.names, dest=args.dest, results=args.results)


if __name__ == "__main__":
    main()
