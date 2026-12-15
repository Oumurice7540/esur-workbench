"""Process-local file revisions. Never persist verification or use it across adapters."""
from functools import wraps
import os
from pathlib import Path

from ..file_revision import file_revision
from .. import contract
from .schema import ModelStatus, ValidationReport

def reference_revision(root):
    return tuple(file_revision(root / name) for name in contract.REFERENCE_HASHES)


def tree_revision(root):
    def entries(folder):
        with os.scandir(folder) as items:
            for entry in items:
                path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False) and not entry.is_junction():
                    yield from entries(path)
                else:
                    yield entry.path, file_revision(path)
    return tuple(sorted(entries(root)))


def verified(method):
    """Freeze metadata with the validated files. A changed bundle needs a new adapter."""
    @wraps(method)
    def check(self):
        with self._lock:
            root = getattr(self, "_bundle_root", None) or self.root
            def revision():
                refs = ()
                if self.engine_name == "k4_catboost":
                    refs = reference_revision(contract.REFERENCE_DIR)
                elif self.engine_name == "r4_a1_optimized":
                    from .adapters.r4_a1_optimized.features import resolve_icd_reference_dir
                    if resolve_icd_reference_dir(root) == contract.REFERENCE_DIR:
                        refs = reference_revision(contract.REFERENCE_DIR)
                return tree_revision(root), refs
            try:
                stamp = revision()
                if self._verified is None:
                    report = method(self)
                    if not report.valid:
                        return report
                    if stamp == revision():
                        self._verified = stamp, report
                        return report
                elif self._verified[0] == stamp:
                    self.validation_hits += 1
                    return self._verified[1]
            except OSError:
                pass
            if self.is_loaded:
                self.unload_model()
            self._set_status(ModelStatus.VALIDATION_FAILED)
            return ValidationReport(False, ModelStatus.VALIDATION_FAILED,
                                    getattr(self, "_bundle_format", "unified_v1"),
                                    errors=("套件或參照檔已變更或無法讀取，請重新整理模型後再試。",))
    return check
