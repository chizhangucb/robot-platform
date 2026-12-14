"""`rplat sim`: look at a simulated station. ``rplat sim view sim6`` renders a camera frame to a PNG."""
from __future__ import annotations

from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json

TARGETS = ("sim6",)
CAMERAS = ("overhead", "front", "wrist")


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Simulated stations.", no_args_is_help=True)

    @grp.command("view")
    def view(
        ctx: typer.Context,
        target: str = typer.Argument(..., help=f"What to render: {', '.join(TARGETS)}."),
        camera: str = typer.Option("overhead", "--camera", "-c", help=f"One of {', '.join(CAMERAS)}, or all."),
        out: Path = typer.Option(None, "--out", "-o", help="PNG path (default sim6_<camera>.png). With --camera all, "
                                 "the camera name is added before the extension."),
        width: int = typer.Option(640, help="Image width in pixels."),
        height: int = typer.Option(480, help="Image height in pixels."),
        renderer: str = typer.Option("auto", help="mujoco, flat, or auto (mujoco when it has a GL context, else flat)."),
        seed: int = typer.Option(None, help="Seed for the ball's starting spot (default: the nominal spot)."),
        as_json: bool = JsonOption,
    ) -> None:
        """Render the cell as its camera sees it and write a PNG."""
        from rplat import slots

        if target not in TARGETS:
            raise typer.BadParameter(f"unknown target {target!r}; known: {', '.join(TARGETS)}", param_hint="TARGET")
        cams = list(CAMERAS) if camera == "all" else [camera]
        if any(c not in CAMERAS for c in cams):
            raise typer.BadParameter(f"unknown camera {camera!r}; cameras: {', '.join(CAMERAS)}, all", param_hint="--camera")
        names = slots.adapters("renderer")
        if renderer == "auto":
            renderer = "mujoco" if "mujoco" in names and names["mujoco"].available()[0] else "flat"
        if renderer not in ("mujoco", "flat"):
            raise typer.BadParameter("renderer is mujoco, flat or auto", param_hint="--renderer")
        ok, why = names[renderer].available()
        if not ok:
            typer.echo(f"renderer {renderer} is not available: {why}", err=True)
            raise typer.Exit(1)
        from PIL import Image

        cell = slots.create("robot", target, initial_condition=None if seed is None else {"seed": seed})
        cell.connect()  # a simulation: it moves nothing real
        draw = slots.create("renderer", renderer)
        written = []
        for cam in cams:
            path = out if out is not None else Path(f"{target}_{cam}.png")
            if len(cams) > 1:
                path = path.with_name(f"{path.stem}_{cam}{path.suffix or '.png'}") if out is not None else path
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(draw.render(cell, cam, width, height)).save(path, format="PNG")
            written.append({"camera": cam, "path": str(path)})
        data = {"target": target, "renderer": renderer, "width": width, "height": height, "seed": seed, "frames": written}
        emit(data, wants_json(ctx, as_json), "\n".join(f"{w['camera']}: {w['path']}" for w in written)
             + f"\n({renderer} renderer, {width}x{height})")

    app.add_typer(grp, name="sim")
