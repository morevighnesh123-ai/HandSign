import ctypes
import os
from ctypes import wintypes

import pytest

from utils.artifacts import staged_output


def test_publish_keeps_existing_output_and_cleans_failed_staging(tmp_path):
    output = tmp_path / "bundle"
    with staged_output(output) as stage:
        assert stage.parent == output.parent.resolve()
        (stage / "result.json").write_text("complete", encoding="utf-8")
        assert not output.exists()
    assert (output / "result.json").read_text(encoding="utf-8") == "complete"
    with pytest.raises(FileExistsError):
        with staged_output(output):
            pytest.fail("Published output must be kept")

    with pytest.raises(RuntimeError, match="incomplete"):
        with staged_output(tmp_path / "failed") as stage:
            (stage / "result.json").touch()
            raise RuntimeError("incomplete")
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.skipif(os.name != "nt", reason="Windows ACL regression")
def test_windows_artifact_inherits_parent_acl(tmp_path):
    parent = tmp_path / "output"
    parent.mkdir()
    output = parent / "bundle"
    with staged_output(output) as stage:
        (stage / "features.csv").touch()
        assert not _acl_is_protected(stage)
    assert not _acl_is_protected(output)
    assert not _acl_is_protected(output / "features.csv")


def _acl_is_protected(path):
    api = ctypes.WinDLL("advapi32", use_last_error=True)
    get_security = api.GetFileSecurityW
    get_security.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                             ctypes.POINTER(wintypes.DWORD))
    get_security.restype = wintypes.BOOL
    get_control = api.GetSecurityDescriptorControl
    get_control.argtypes = (wintypes.LPVOID, ctypes.POINTER(wintypes.WORD), ctypes.POINTER(wintypes.DWORD))
    get_control.restype = wintypes.BOOL

    dacl_information = 4
    size = wintypes.DWORD()
    get_security(str(path), dacl_information, None, 0, ctypes.byref(size))
    if not size.value:
        raise ctypes.WinError(ctypes.get_last_error())
    descriptor = ctypes.create_string_buffer(size.value)
    if not get_security(str(path), dacl_information, descriptor, size, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    control, revision = wintypes.WORD(), wintypes.DWORD()
    if not get_control(descriptor, ctypes.byref(control), ctypes.byref(revision)):
        raise ctypes.WinError(ctypes.get_last_error())
    return bool(control.value & 0x1000)  # SE_DACL_PROTECTED
