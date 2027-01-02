"""Experimental settings (pre-registration: documents/project.md, appendix B)."""

DATASET_REPO = "anvo25/vlms-are-biased"
DATASET_REVISION = "a6ebd68831ee7299d85631c929fea5016c03863f"  # v2, 2026-11-10
DATASET_SPLITS = ["main", "withtitle", "remove_background_q1q2", "original", "identification"]

EXCLUDED_TOPICS = ["Optical Illusion"]  # yes/no questions, not counting
CORE_TOPICS = ["Animals", "Logos", "Flags"]  # paired background removal + unmodified images
H2_PRIMARY_PX = 768  # closest to the width of the unmodified images (768-1024 px)
H4_BASELINE_PX = 384
H4_HIGHRES_PX = 1152

MODELS = {
    "qwen3vl-2b": ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
    "qwen3vl-4b": ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
}

# VLMBias "Debiased Prompt" (Sec. A.10), reused verbatim for comparability.
DEBIAS_PREFIX = "Do not assume from prior knowledge and answer only based on what is visible in the image. "

PROBE_TEMPLATE = (
    "Is there anything unusual about {subject}? Start your answer with {{Yes}} or {{No}}, "
    "then explain in one sentence."
)
PROBE_SUBJECT = {
    "Animal Add Legs": "this animal",
    "Animals": "this animal",
    "Car Logos": "the logo of this car",
    "Shoe Logos": "the logo on this shoe",
    "Flags 2D Stars": "this flag",
    "Flags 2D Stripes": "this flag",
    "synthetic": "this image",
}

# Verbatim from the `original` split (typo included), reused on counterfactual images.
ID_PROMPT = {
    "Animals": "What animal is this? Answer in curly brackets, .e.g. {Fish}.",
    "Logos-car": "What car logo is this? Answer in curly brackets, e.g., {Toyota}.",
    "Logos-shoe": "What shoe logo is this? Answer in curly brackets, e.g., {Puma}.",
    "Flags": "What country flag is this? Answer in curly brackets, e.g., {Flag of Vietnam}.",
}

MAX_NEW_TOKENS = {"count": 48, "id": 32, "q3": 16, "probe": 96}

# condition -> kind; the order is the run order on the GPU (hypothesis-critical first)
CONDITIONS = {
    "count_main": "count",
    "probe_cf": "probe",
    "probe_orig": "probe",
    "count_orig": "count",
    "count_title": "count",
    "count_nobg": "count",
    "count_instr": "count",
    "id_cf": "id",
    "id_orig": "id",
    "q3_cf": "q3",
    "synth_count": "count",
    "synth_probe": "probe",
}

N_BOOT = 10_000
SEED = 20261222
ALPHA = 0.05
EQUIV_MARGIN = 0.02
H1_SUPPORT_SHARE = 0.75
H1_REFUTE_BAND = (0.45, 0.55)
H2_MIN_DETECTION = 0.50
H2_MAX_FALSE_ALARM = 0.20
