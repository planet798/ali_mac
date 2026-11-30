"""File transfers shared by the Phase 2B resume paths."""

from shutil import copyfile


def copy_atomic(source, target):
    temp = target.with_suffix(target.suffix + ".sync.tmp")
    try:
        copyfile(source, temp)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
