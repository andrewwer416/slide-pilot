"""Launch the page-bound diagram tools from any client working directory."""

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from match_reader.__main__ import main

    sys.argv.insert(1, "mcp")
    raise SystemExit(main())
