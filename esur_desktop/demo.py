"""Fit a disposable CatBoost model using only hand-authored artificial cases."""

from functools import lru_cache
from itertools import product

from catboost import CatBoostClassifier

from .contract import CATEGORICAL, DX, LEVELS, check_references, diagnosis_levels, parse_input, prepare_rows
from .inference import LoadedModel, Provenance, validate_model


DEMO = Provenance("合成 CatBoost K4 欄位展示 v1", 0.55, "人工指定展示門檻", demo=True)


def example_fields():
    return {
        "hage_y": "52", "psex": "2", "TRI_triageid": "2", DX: "K35.80", "consult": "1",
        "IMG_CT": "1", "IMG_Xray": "0", "IMG_chestXray": "0", "IMG_MRI": "0",
        "VS_hbp1": "117", "VS_lbp1": "75", "VS_pulse1": "91", "VS_breathe1": "18", "VS_breathe3": "0",
        "VS_spo21": "98", "LAB_WBC": "8", "LAB_BAND": "0",
    }


@lru_cache(maxsize=1)
def load_demo():
    check_references()
    rows, labels = [], []
    for dx, wbc, age, ct, pulse, repeat in product(range(2), range(3), range(2), range(2), range(2), range(2)):
        record = {
            DX: ("Z00.00", "K35.80")[dx], "LAB_WBC": ("", "8", "19")[wbc],
            "hage_y": ("29", "68")[age], "IMG_CT": str(ct), "IMG_MRI": "0", "IMG_chestXray": "0",
            "IMG_Xray": "0", "consult": str(repeat), "VS_hbp1": "117", "VS_lbp1": "75",
            "VS_pulse1": ("82", "108")[pulse], "VS_breathe3": ("", "0")[repeat], "LAB_BAND": "0",
        }
        rows.append(parse_input(record))
        # This rule exists only to create varied artificial labels for SHAP.
        labels.append(int(3 * dx + (0, -2, 2)[wbc] + ct + pulse + (age and repeat) >= 3))
    hierarchy = diagnosis_levels(rows)
    known_levels = {level: frozenset(hierarchy[level].dropna()) for level in LEVELS}
    frame = prepare_rows(rows, known_levels)
    model = CatBoostClassifier(iterations=56, depth=4, learning_rate=0.18, thread_count=2,
                              random_seed=1729, verbose=False, allow_writing_files=False)
    model.fit(frame, labels, cat_features=list(CATEGORICAL))
    validate_model(model)
    return LoadedModel(model, known_levels, DEMO)
