"""Resolve catcher JPGs from the local database.

Replaces the internal cloud JPG fetch. In the public release the
``process`` pipeline writes each catcher's JPG to local disk and records the
path in ``ProcessedCatcher.processed_jpg``. Given a list of catcher IDs, this
looks those paths up and copies the files into a destination directory as
``{id}.jpg`` (the naming the CV inference scripts expect).
"""

import os
import shutil

import yeast_lifespan_machine as ylm


def resolve_jpgs_from_db(catcher_ids, dest_dir=".", verbose=False):
    """Copy the local JPGs for ``catcher_ids`` into ``dest_dir`` as ``{id}.jpg``.

    Args:
        catcher_ids (list[int]): ProcessedCatcher primary keys.
        dest_dir (str): Directory to copy the JPGs into (created if needed).
        verbose (bool): Print progress.

    Returns:
        list[str]: Local paths of the copied JPGs, one per catcher id.
    """
    assert isinstance(catcher_ids, list), "catcher_ids must be a list"
    assert all(
        isinstance(i, int) for i in catcher_ids
    ), "all elements of catcher_ids must be integers"

    if not hasattr(ylm.db, "models"):
        ylm.db.connect()

    os.makedirs(dest_dir, exist_ok=True)

    catchers = {
        c.id: c
        for c in ylm.db.models.ProcessedCatcher.objects.filter(id__in=catcher_ids)
    }
    missing_ids = [i for i in catcher_ids if i not in catchers]
    if missing_ids:
        raise ValueError(f"No ProcessedCatcher found for ids: {missing_ids}")

    ret_paths = []
    for cid in catcher_ids:
        catcher = catchers[cid]
        src = catcher.processed_jpg
        if not src:
            raise ValueError(f"Catcher {cid} has no processed_jpg path recorded")
        if src.startswith("gs://") or src.startswith("https://"):
            raise ValueError(
                f"Catcher {cid} processed_jpg is a cloud URI ({src}); the public "
                "release supports local paths only. Re-run the local `process` "
                "pipeline so processed_jpg points at a local file."
            )
        if not os.path.exists(src):
            raise FileNotFoundError(f"Catcher {cid} JPG not found on disk: {src}")
        dest = os.path.join(dest_dir, f"{cid}.jpg")
        shutil.copy2(src, dest)
        ret_paths.append(dest)
        if verbose:
            print(f"Copied catcher {cid} JPG -> {dest}")

    if verbose:
        print(f"Resolved {len(ret_paths)} JPGs into {dest_dir}")
    return ret_paths
