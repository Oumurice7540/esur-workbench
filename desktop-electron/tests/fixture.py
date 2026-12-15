"""Write artificial import files and a parity result using the shared Python model pipeline."""

from pathlib import Path
import csv
import json
import sys

from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_model_runtime import _build_synthetic_k4_bundle
from esur_desktop import contract, demo, explanation, inference, registry


def main():
    directory = Path(sys.argv[1])
    rows = [
        dict(demo.example_fields(), hage_y="39"),
        dict(demo.example_fields(), hage_y="0", LAB_WBC="19", VS_pulse1="108"),
        dict(demo.example_fields(), hage_y="61"),
    ]
    headers = ("hisnummark", *contract.RAW_ORDER, "OPwithin72hr")
    records = [(f"ARTIFICIAL-{index}", *(row.get(name) for name in contract.RAW_ORDER), None)
               for index, row in enumerate(rows, start=1)]

    workbook = Workbook()
    workbook.active.append(["欄位說明"])
    workbook.active.append(headers)
    for record in records:
        workbook.active.append(record)
    workbook.save(directory / "artificial.xlsx")
    workbook.close()

    with (directory / "artificial.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(records)

    private = directory / "workspace"
    bundle = _build_synthetic_k4_bundle(private / "imported-default")
    model = registry.ModelRegistry(original_bundle=bundle, private_dir=private, historical=False).default_model
    if model is None:
        raise RuntimeError("Parity test needs a local verified model bundle.")
    loaded = inference.load_bundle(model.bundle_path)
    fields = rows[1]
    panel = contract.prepare_rows([contract.parse_input(fields)], loaded.known_levels)
    result, pool = inference.predict(loaded, panel)
    shap = explanation.explain(loaded, panel, pool, fields, result)
    print(json.dumps({
        "model": model.model_id,
        "score": result.score,
        "threshold": result.provenance.threshold,
        "positive": result.positive,
        "raw": result.raw_score,
        "featureOrder": loaded.feature_order,
        "groups": {item.name: item.value for item in shap.factors},
    }))


if __name__ == "__main__":
    main()
