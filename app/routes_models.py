"""Model integrity progress for the React splash screen.

`roop.model_integrity.verify_and_repair` runs inside core.pre_check while the
API thread is already serving. This route exposes its snapshot, and is the one
route that must answer before configuration exists -- the splash polls it
precisely during that window -- so it does not consult CFG.

`/engines` says which swap engines can run here (docs/ENGINE_ROUTING.md).
"""

from fastapi import APIRouter

from roop import model_integrity

router = APIRouter(prefix="/api/models")


@router.get("/integrity")
def integrity_status():
    return model_integrity.get_status()


@router.get("/engines")
def engine_inventory():
    from roop.engine_inventory import inventory
    return inventory()
