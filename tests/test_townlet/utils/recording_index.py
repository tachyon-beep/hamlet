"""Publish fixture bytes through the scoped recording index."""

import hashlib
from pathlib import Path

import lz4.frame
import msgpack

from townlet.demo.database import DemoDatabase
from townlet.recording.data_structures import deserialize_metadata


def index_fixture(db: DemoDatabase, path: Path, *, root: Path, run_id: str, lane: int, reason: str) -> None:
    compressed = path.read_bytes()
    serialized = lz4.frame.decompress(compressed)
    data = msgpack.unpackb(serialized, raw=False)
    metadata = deserialize_metadata(data["metadata"])
    db.insert_scoped_recording(
        run_id=run_id,
        lane=lane,
        sequence=metadata.episode_id,
        generation=0,
        file_path=str(path.relative_to(root)),
        legacy_file_path=None,
        codec="lz4",
        file_sha256=hashlib.sha256(compressed).hexdigest(),
        frame_count=len(data["steps"]),
        final_done=data["steps"][-1]["done"],
        metadata=metadata,
        legacy=False,
        reason=reason,
        file_size=len(serialized),
        compressed_size=len(compressed),
    )
