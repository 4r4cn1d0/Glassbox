"""Command-line entrypoint for Glassbox."""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level Glassbox parser."""
    parser = argparse.ArgumentParser(
        prog="glassbox",
        description="Causal interpretability workbench for safety research.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="glassbox 0.1.0",
    )

    subparsers = parser.add_subparsers(dest="command")

    for command, help_text in (
        ("experiment", "Run a YAML-defined experiment."),
        ("diff", "Compare internal representations for two prompts."),
        ("localize", "Localize behavior to model components."),
        ("discover", "Discover and validate candidate circuits."),
    ):
        subparser = subparsers.add_parser(command, help=help_text)
        subparser.set_defaults(_pending_command=command)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the Glassbox CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    pending_command = getattr(args, "_pending_command", None)
    if pending_command:
        parser.error(
            f"'{pending_command}' is planned for a later implementation phase and "
            "is not available yet."
        )

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
