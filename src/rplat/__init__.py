"""Robot deployment platform."""


def __getattr__(name: str):
    if name == "__version__":
        from importlib import metadata
        return metadata.version("rplat")
    raise AttributeError(name)


def main() -> None:
    """Console entry point. Lazy so importing ``rplat`` stays cheap."""
    from rplat.cli import main as _main
    _main()
