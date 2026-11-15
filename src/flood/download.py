"""Compatibility entry point; prefer :mod:`flood.data.download`."""

from flood.data.download import *  # noqa: F403

if __name__ == "__main__":
    main()
