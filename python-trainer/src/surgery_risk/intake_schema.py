"""Reviewed source column names only; NOT a training feature allowlist.

Names come from the supplied dictionary, not from patient records.
The user confirmed first laboratory results are available at prediction time.
Other candidate features still need their own availability review.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class IntakeField:
    role: str
    numeric: bool = False


def build_intake_schema() -> dict[str, IntakeField]:
    fields = {}

    def add(names, role, numeric=False):
        for name in names.split():
            if name in fields:
                raise RuntimeError("Duplicate internal intake field")
            fields[name] = IntakeField(role, numeric)

    add("hisnummark hcaseno", "identifier_only")
    add("OPwithin72hr", "target_candidate", True)
    add("age etgcs etrts hurt", "baseline_candidate", True)
    # GCS component columns contain source codes (including C/T/A). Keep their
    # codes without assigning clinical meanings or coercing them to scores.
    add("psex hemgtype hintype gcschang systemid ccompid triageid etgcse etgcsv etgcsm",
        "baseline_candidate")
    add("admdt admtm etdt ettm", "time_audit_only")
    add("hsect hicd10_0", "availability_unconfirmed")
    add("disdt distm hdistype ER_LOS_min ER_LOS_hr opdt optm surgery_type surgery_sect "
        "surgery_name surgery_diagnosis IPhcaseno IPadmdt IPadmtm IPdisdt IPdistm "
        "IPhsect IPhintype IPhdistype IP_ophcaseno IP_opdt IP_optm IP_surgery_type "
        "IP_surgery_sect IP_surgery_name IP_surgery_diagnosis EROP IPOP surgery "
        "surgery_date surgery_time", "exclude_outcome_or_late")
    add("OPtm_min OPtm_hr", "label_audit_only", True)
    for prefix, first, last in (
        ("hicd10_", 1, 7), ("oppfcode", 1, 4), ("opicd10_", 1, 3),
        ("IPhicd10_", 0, 7), ("IP_oppfcode", 1, 4), ("IP_opicd10_", 1, 8),
    ):
        add(" ".join(f"{prefix}{i}" for i in range(first, last + 1)), "exclude_outcome_or_late")
    for i in range(1, 11):
        add(" ".join(f"{prefix}{i}" for prefix in ("hbp", "lbp", "pulse", "temper", "breathe", "spo2")),
            "first_vital_candidate" if i == 1 else "repeat_vital_time_unconfirmed", True)
    add(" ".join(f"gturn{i}" for i in range(1, 15)), "baseline_candidate")
    add(" ".join(f"teamon_{kind}{i}" for kind in ("N", "T") for i in range(1, 6)),
        "availability_unconfirmed")
    add(" ".join(f"teamon{i}" for i in range(1, 6)), "availability_unconfirmed")
    add("teamflag teamdt teamtm", "availability_unconfirmed")
    add("RTALP RTANTI RTAPTT RTATYLYM RTBAND RTBASO RTBLAST RTBUN RTCREA RTCRPP "
        "RTDBIL RTEGFR RTEOSINO RTGGT RTGOT RTGPT RTHCT RTHGB RTINR RTLACT RTLDH "
        "RTLYM RTMCB RTMCH RTMCHC RTMCV RTMETA RTMG RTMONO RTMPV RTMYELO RTNA "
        "RTNRBC RTPDW RTPLATE RTPROMYE RTPT RTRBC RTRDW RTSEG RTTBIL RTWBC",
        "first_lab_available_candidate", True)
    add("blood_transfusion intubat endo chest_intubation Chest_Xray Scalar_ECG",
        "procedure_time_unconfirmed")
    return fields


INTAKE_FIELDS = build_intake_schema()
# User statement: every measurement precedes prediction. Restrict this new
# confirmation to repeated vital measurements, not diagnoses/procedures/teams.
CONFIRMED_REPEAT_VITAL_FIELDS = tuple(
    f"{prefix}{i}" for i in range(2, 11)
    for prefix in ("hbp", "lbp", "pulse", "temper", "breathe", "spo2")
)
REPEAT_VITAL_CONFIRMATION = "user_confirmed_measurements_before_prediction"
REQUIRED_AUDIT_FIELDS = ("hisnummark", "hcaseno", "OPwithin72hr")

# Source interpretation confirmed by the user on 2026-10-16. These definitions
# do not establish laboratory units or an exact per-encounter prediction time.
PREDICTION_TIME = "after_initial_lab_results_available"
LAB_COLUMN_AUTHORITY = "english_column_codes"
TARGET_WINDOW_HOURS = 72


def within_target_window(hours: float) -> bool:
    """Surgery from arrival through hour 72 inclusive; negative times excluded."""
    return 0 <= hours <= TARGET_WINDOW_HOURS
