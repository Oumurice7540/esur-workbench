import os
from stat import S_ISDIR, S_ISLNK

if os.name == "nt":
    import ctypes
    from ctypes import wintypes
    import msvcrt

    # st_ctime on Windows is creation time. NTFS ChangeTime also catches a
    # same-size overwrite followed by restoration of the last-write time.
    _basic = ctypes.windll.kernel32.GetFileInformationByHandleEx
    _basic.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _basic.restype = wintypes.BOOL


def file_revision(path):
    st = path.lstat()
    change = st.st_ctime_ns
    if os.name == "nt" and not (S_ISDIR(st.st_mode) or S_ISLNK(st.st_mode)):
        info = (ctypes.c_int64 * 5)()
        with path.open("rb", buffering=0) as stream:
            if not _basic(msvcrt.get_osfhandle(stream.fileno()), 0, info, ctypes.sizeof(info)):
                raise ctypes.WinError()
        change = info[3]
    return st.st_mode, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, change


