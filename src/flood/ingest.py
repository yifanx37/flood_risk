"""Compatibility entry point; prefer :mod:`flood.data.ingest`."""

from flood.data.ingest import *  # noqa: F403

if __name__ == "__main__":
    main()
