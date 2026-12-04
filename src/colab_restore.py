"""Colab 복원 ZIP을 검증하고, 기존 파일을 덮어쓰지 않고 복원합니다."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile


def restore_bundle(data: bytes, destination: Path, expected_sha256: str,
                   manifest_name: str = "restore_manifest.json", expected_count: int = 3,
                   bundle_label: str = "pathway_4b_restore.zip") -> dict:
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"선택한 ZIP이 다릅니다. {bundle_label}을 선택하세요.")
    destination = Path(destination).resolve()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        manifest = json.loads(archive.read(manifest_name))
        if manifest.get("image_count") != expected_count:
            raise ValueError("복원할 사진 수가 올바르지 않습니다.")
        if len(names) != len(set(names)) or set(names) != set(manifest["files"]) | {manifest_name}:
            raise ValueError("복원 ZIP의 파일 구성이 올바르지 않습니다.")
        staged = []
        for name, digest in manifest["files"].items():
            member = PurePosixPath(name)
            if member.is_absolute() or ".." in member.parts or "\\" in name:
                raise ValueError("허용되지 않은 ZIP 경로입니다.")
            target = (destination / name).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("복원 경로가 프로젝트 밖입니다.")
            info = archive.getinfo(name)
            if info.file_size > 10 * 1024**2:
                raise ValueError("복원 파일 크기가 예상보다 큽니다.")
            content = archive.read(name)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError("복원 파일 해시가 일치하지 않습니다.")
            if target.exists() and target.read_bytes() != content:
                raise FileExistsError(f"기존 파일을 덮어쓰지 않습니다: {name}")
            staged.append((target, content))
    for target, content in staged:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return manifest
