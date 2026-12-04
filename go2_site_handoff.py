"""Build a deterministic, read-only Go2 commissioning handoff, without private inputs."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from go2_handoff_integrity import encode_manifest, manifest_for, verify_archive

_ROOT = Path(__file__).resolve().parent
_SOURCE = (
    "go2_avoidance.py", "go2_commissioning.py", "go2_commissioning_measurement.py",
    "go2_commissioning_scope.py", "go2_fleet_evidence.py", "go2_fleet_shadow.py",
    "go2_fleet_terrain.py", "go2_formation_route.py", "go2_map_localization.py",
    "go2_navigation_dispatch_lab.py", "go2_navigation_run.py", "go2_replay_clock.py",
    "go2_shadow_capture.py", "go2_site_replay.py", "go2_stop_observation.py",
    "go2_terrain_safety.py", "lidar_mapping.py", "lidar_relief.py",
    "motion_authority.py", "offline_nav_map.py", "offline_navigation.py",
)
_DOCS = {
    "docs/field-handoff.md":"Go2现场交接说明.md",
    "docs/field-record-template.md":"Go2现场验收记录模板.md",
    "docs/acceptance-checklist.md":"Go2控制与导航重构验收清单.md",
}
_FLEET = {
    "fleet.good.simulated.json","fleet.wrong-boot.simulated.json","map.go2map","map.pcd",
    "observations.json","odom-A.pcd","odom-B.pcd","stop-A.json","stop-B.json",
    "terrain-A.json","terrain-B.json",
}
_COMMISSIONING = {
    "commissioning.complete.simulated.json","commissioning.incomplete.simulated.json",
    "commissioning.wrong-scope.simulated.json","map.go2map","protocol.simulated.json",
}
_TRIAL_FILE = re.compile(r"sim-trial-[0-9]{3}\.(?:raw|observation|wrong-scope)\.json")
_README = """# Go2 现场交接包（只读）

**没有现场签认、没有实机放行。** 不包含设备配置、凭据、实测场地点云、桌面程序或通信 SDK。

1. 先与可信渠道另行提供的 ZIP SHA-256 核对。仅内部清单一致不代表作者或内容已认证。
2. 解压到新目录，用 `python -B reproduce.py --verify-only` 校验（仅标准库，可从别的目录传入脚本绝对路径）。
3. 有 Python 3.12 和 `requirements-offline.txt` 中的依赖时，用 `python -B reproduce.py` 复跑包内示例。依赖请从可信离线介质另行预装，本包不联网或安装依赖。报告写至 stdout，保存时用包外路径。
4. 看 `docs/field-handoff.md`，复制 `docs/field-record-template.md` 到包外供现场填写。原始 ZIP 和解包内容保持只读。代码重放不替代现场测量或验收。Windows/macOS 的解释器和依赖需由现场确认，本包不是平台安装程序。

包内几何、位姿、反馈、试验门限全部是程序生成的模拟样例。MANIFEST 的 build_revision 是所记录的 Git 基础版本，实际交付代码以文件指纹和整个 ZIP 指纹为准，不代表工作树当时无未提交改动。重跑只覆盖报告逐项列明的软件路径；不是全仓回归，模拟停稳不代表实机停稳。
"""


def _project_bytes(relative):
    path = _ROOT/relative
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(_ROOT):
        raise ValueError(f"Expected a regular allowlisted source: {relative}")
    return path.read_bytes()


def _json(document):
    return (json.dumps(document,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()


def _fixture_bytes(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected ordinary generated fixture bytes")
    return path.read_bytes()


def _fixtures():
    # These imports are only needed when generating the ZIP, not when
    # inspecting it using the stdlib integrity verifier.
    from examples.make_go2_commissioning_fixture import make_fixture as commissioning
    from examples.make_go2_fleet_shadow_fixture import make_fixture as fleet
    from examples.make_go2_site_fixture import stop_raw_clock_document, terrain_raw_clock_document

    out = {
        "cases/site/terrain.raw-clock.simulated.json":_json(terrain_raw_clock_document()),
        "cases/site/stop.raw-clock.simulated.json":_json(stop_raw_clock_document()),
    }
    with TemporaryDirectory(prefix="go2-handoff-simulated-") as scratch:
        root = Path(scratch)
        cases = root/"fleet"
        fleet(cases,synthetic_only=True)
        items = {p.name:p for p in cases.iterdir()}
        if set(items)!=_FLEET:
            raise ValueError("Unexpected fleet fixture files")
        for name,p in items.items():
            out[f"cases/fleet/{name}"] = _fixture_bytes(p)
        cases = root/"commissioning"
        commissioning(cases,synthetic_only=True)
        items = {p.name:p for p in cases.iterdir()}
        if not _COMMISSIONING <= set(items) or any(
                _TRIAL_FILE.fullmatch(name) is None for name in set(items)-_COMMISSIONING):
            raise ValueError("Unexpected commissioning fixture files")
        for name,p in items.items():
            out[f"cases/commissioning/{name}"] = _fixture_bytes(p)
    return out


def build_handoff(output, *, build_revision):
    """Write and reopen a fresh deterministic ZIP; never overwrite another handoff."""
    output=Path(output).absolute()
    if output.suffix.lower()!=".zip" or output.exists() or output.is_symlink():
        raise ValueError("Expected a fresh .zip output path")
    if not output.parent.is_dir():
        raise ValueError("Output parent directory must exist")
    contents={f"source/{n}":_project_bytes(n) for n in _SOURCE}
    contents.update({p:_project_bytes(f"docs/{n}") for p,n in _DOCS.items()})
    # Use relative filenames inside Markdown when copying internal docs.
    links={name:name_on_zip.split("/")[-1] for name_on_zip,name in _DOCS.items()}
    for name in _DOCS:
        doc=contents[name].decode("utf-8")
        for source, target in links.items():
            doc=doc.replace(f"]({source})",f"]({target})")
        if name=="docs/acceptance-checklist.md":
            doc=("> 这是仓库验收清单的副本。仓库专用命令、桌面和历史配准夹具不随包分发；"
                 "在解包目录内以 [README](../README.md) 的命令为准。\n\n"+doc)
        contents[name]=doc.encode("utf-8")
    contents.update(_fixtures())
    contents.update({
        "README.md":_README.encode(),
        "requirements-offline.txt":b"numpy==2.2.6\nopencv-python==4.13.0.92\n",
        "examples/offline_navigation_demo.json":_project_bytes("examples/offline_navigation_demo.json"),
        "reproduce.py":_project_bytes("go2_handoff_reproduce.py"),
        "go2_handoff_integrity.py":_project_bytes("go2_handoff_integrity.py"),
    })
    manifest=manifest_for(contents,build_revision=build_revision)
    entries={**contents,"MANIFEST.json":encode_manifest(manifest)}
    tmp=None
    try:
        with NamedTemporaryFile(prefix=".go2-handoff-",suffix=".zip",dir=output.parent,
                                delete=False) as f:
            tmp=Path(f.name)
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=6) as archive:
            for name,data in sorted(entries.items()):
                item=ZipInfo(name,date_time=(2000,1,1,0,0,0))
                item.create_system=3
                item.external_attr=0o100644 << 16
                item.compress_type=ZIP_DEFLATED
                archive.writestr(item,data,compresslevel=6)
        proposed=sha256(tmp.read_bytes()).hexdigest()
        verify_archive(tmp,expected_sha256=proposed)
        # An atomic hard-link when available, otherwise exclusive create.
        # Neither branch will overwrite a racing existing destination.
        try:
            os.link(tmp,output)
        except FileExistsError:
            raise
        except OSError:
            fd=os.open(output,os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os,"O_BINARY",0),0o600)
            try:
                with os.fdopen(fd,"wb") as export:
                    export.write(tmp.read_bytes())
            except BaseException:
                output.unlink(missing_ok=True)
                raise
        # The final portable file must no longer share its inode with
        # the staging name (the verifier rejects linked files).
        tmp.unlink()
        tmp=None
        result=verify_archive(output,expected_sha256=proposed)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return {"path":str(output),"sha256":result["archive_sha256"],
            "file_count":result["file_count"],"field_status":"not_verified",
            "motion_authorized":False}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,help="Fresh .zip path")
    parser.add_argument("--build-revision",required=True,help="Recorded Git base revision, not a clean-build claim")
    args=parser.parse_args(argv)
    try:
        print(json.dumps(build_handoff(args.output,build_revision=args.build_revision),ensure_ascii=False,indent=2))
    except (OSError,ValueError) as exc:
        print(f"{parser.prog}: {exc}",file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    sys.exit(main())
