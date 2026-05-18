"""Validate filesystem paths for job-scoped media serving."""

from __future__ import annotations


def is_allowed_artifact_relative(rel_posix: str, topics: set[str]) -> bool:
    """
    Return True if rel_posix is a safe project-relative path under known roots
    and scoped to one of the given topic slugs.
    """
    if not rel_posix or not topics:
        return False
    if rel_posix.startswith(("/", "\\")) or ".." in rel_posix:
        return False

    parts = rel_posix.split("/")
    if any(not p for p in parts):
        return False

    if len(parts) == 3 and parts[0] == "moviegen" and parts[1] == "videos":
        name = parts[2]
        return name.endswith(".mp4") and name[: -len(".mp4")] in topics

    if len(parts) < 4:
        return False

    root, kind, topic = parts[0], parts[1], parts[2]
    if topic not in topics:
        return False

    if root == "videogen" and kind == "images":
        return True
    if root == "videogen" and kind == "videos":
        return True
    if root == "moviegen" and kind == "layouts":
        return True

    return False
