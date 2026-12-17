"""The part of the Isaac Lab simulator that runs next to Isaac Lab, on a box with an NVIDIA RTX GPU.

A station on this Mac (robot adapter ``sim6_isaac``, simulator adapters ``isaac_lab`` and ``fake_isaac``) talks to
it over ``wire.py``; ``server.py`` serves one cell to one station at a time; ``isaac_lab_backend.py`` is the cell in
Isaac Lab. Standard library at the top of every module here, so the package imports anywhere (discovery scans it).

Running it on the GPU box. Isaac Lab 3.0 pins MuJoCo below 3.13 and rplat needs 4.1 or later, so the two cannot share
one environment (``uv lock`` says so). The server runs in Isaac Lab's own Python with rplat added without its
dependencies. Beyond the standard library, numpy and Isaac Lab, the server needs pyyaml, pydantic and mujoco (any
version: it reads the pinned MJCF's values for the scene digest it reports; Isaac Lab brings one through newton).
The server checks all of them before Isaac Sim starts and names what is missing:

    pip install --no-deps <rplat checkout>        # in Isaac Lab's Python (the isaac-lab container's)
    pip install pyyaml pydantic                   # if the server says they are missing
    python -m rplat.adapters.simulator.isaac_server --listen tcp://127.0.0.1:8900

and on the station: ``ssh -N -L 8900:127.0.0.1:8900 <box>``, then ``RPLAT_ISAAC_SERVER=tcp://127.0.0.1:8900``.
The server listens on loopback only: the tunnel is the way in.
"""
