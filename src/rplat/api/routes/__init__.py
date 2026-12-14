"""Route modules. Each public module defines ``router`` (a FastAPI ``APIRouter``) and is found by name.

Every route here requires login unless its module sets ``PUBLIC = True`` (only ``health`` does).
"""
