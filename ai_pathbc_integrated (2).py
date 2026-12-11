"""
AI-PathBC - Integrated MultiResolutionResNet50 Streamlit prototype
=================================================================

This application loads the user's trained MultiResolutionResNet50 checkpoint
and runs inference on two microscope/WSI fields, with three corresponding
model inputs per field: Level 0, Level 1 and Level 2.

Model configuration carried forward from the training/inference application:
- Architecture: MultiResolutionResNet50
- Shared ResNet50 encoder
- Classifier: 6144 -> 1024 -> 256 -> 2
- Input: three RGB tensors, each resized to 512 x 512
- Transform: Resize((512, 512)) + ToTensor()
- No mean/std normalisation
- Class mapping: 0 = TNBC, 1 = Luminal
- Checkpoint must contain "model_state_dict"

IMPORTANT:
The model's Level 0/1/2 inputs must be corresponding image regions prepared
in the same way as the model's training pipeline. They are NOT simply three
arbitrary objective magnifications, nor should one microscope image be copied
or resized three times to imitate the three inputs.

The WSI-trained model has not been established as valid for microscope-camera
or smartphone microscope images. Predictions on such images are exploratory
research outputs only, not clinical results. Pathologists retain final authority.

Run:
    conda activate histopath
    pip install streamlit torch torchvision pillow pandas numpy
    streamlit run ai_pathbc_integrated.py
"""

from __future__ import annotations

import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageStat, UnidentifiedImageError
from torchvision import models, transforms


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI-PathBC | Integrated AI Analysis",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_NAME = "AI-PathBC"
APP_VERSION = "1.0 - Integrated research prototype"
PATCH_SIZE = 512
LEVELS = ("level0", "level1", "level2")
FIELD_NUMBERS = (1, 2)

CLASS_NAMES = {
    0: "TNBC",
    1: "Luminal",
}

# Look for the checkpoint next to this script, wherever the folder lives.
DEFAULT_MODEL_PATH = str(
    Path(__file__).resolve().parent / "best_multiresolution_model.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SAVE_DIR = Path("AI_PathBC_Integrated_Cases")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

SAFETY_TEXT = (
    "Research prototype only. Not a medical device. Model outputs must not "
    "be used to diagnose cancer, select treatment, or replace a qualified "
    "pathologist. The WSI-trained model has not been validated for "
    "microscope-camera or smartphone microscope images."
)

INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((PATCH_SIZE, PATCH_SIZE)),
    transforms.ToTensor(),
])


# ============================================================
# 2. SESSION STATE
# ============================================================

def make_case_id() -> str:
    return f"APBC-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:5].upper()}"


def initialise_state() -> None:
    defaults = {
        "case": {
            "case_id": make_case_id(),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "patient_code": "",
            "age": None,
            "specimen_type": "Core needle biopsy",
            "specimen_site": "",
            "clinical_notes": "",
        },
        "images": {},
        "field_metadata": {
            1: {"source": "Microscope camera", "magnification": "Unknown / not recorded"},
            2: {"source": "Microscope camera", "magnification": "Unknown / not recorded"},
        },
        "upload_version": 0,
        "ai_results": None,
        "reviewer_code": "",
        "review_status": "Not reviewed",
        "review_agreement": "Not yet assessed",
        "pathologist_interpretation": "",
        "review_notes": "",
        "report_text": "",
        "saved_folder": "",
        "checkpoint_path": DEFAULT_MODEL_PATH,
        "level_input_acknowledged": False,
        "research_use_acknowledged": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialise_state()


def reset_case() -> None:
    st.session_state.case = {
        "case_id": make_case_id(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "patient_code": "",
        "age": None,
        "specimen_type": "Core needle biopsy",
        "specimen_site": "",
        "clinical_notes": "",
    }
    st.session_state.images = {}
    st.session_state.field_metadata = {
        1: {"source": "Microscope camera", "magnification": "Unknown / not recorded"},
        2: {"source": "Microscope camera", "magnification": "Unknown / not recorded"},
    }
    st.session_state.ai_results = None
    st.session_state.reviewer_code = ""
    st.session_state.review_status = "Not reviewed"
    st.session_state.review_agreement = "Not yet assessed"
    st.session_state.pathologist_interpretation = ""
    st.session_state.review_notes = ""
    st.session_state.report_text = ""
    st.session_state.saved_folder = ""
    st.session_state.upload_version += 1
    st.session_state.level_input_acknowledged = False
    st.session_state.research_use_acknowledged = False


# ============================================================
# 3. EXACT MULTIRESOLUTION MODEL ARCHITECTURE
# ============================================================

class MultiResolutionResNet50(nn.Module):
    """Architecture matching the saved MultiResolutionResNet50 checkpoint."""

    def __init__(self, pretrained: bool = False):
        super().__init__()

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        base_model = models.resnet50(weights=weights)

        self.encoder = nn.Sequential(*list(base_model.children())[:-1])
        self.feature_dim = 2048

        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim * 3, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 2),
        )

    def forward(
        self,
        image0: torch.Tensor,
        image1: torch.Tensor,
        image2: torch.Tensor,
    ) -> torch.Tensor:
        f0 = torch.flatten(self.encoder(image0), start_dim=1)
        f1 = torch.flatten(self.encoder(image1), start_dim=1)
        f2 = torch.flatten(self.encoder(image2), start_dim=1)
        fused = torch.cat([f0, f1, f2], dim=1)
        return self.classifier(fused)


# ============================================================
# 4. LOAD CHECKPOINT
# ============================================================

@st.cache_resource(show_spinner=False)
def load_trained_model(model_path: str, modified_time: float):
    """
    Load the exact checkpoint architecture.
    modified_time is included in the cache key so replacing the checkpoint
    causes Streamlit to reload it.
    """
    path = Path(model_path)

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        checkpoint = torch.load(
            path,
            map_location=DEVICE,
            weights_only=True,
        )
    except TypeError:
        # Compatibility with PyTorch releases without weights_only.
        checkpoint = torch.load(path, map_location=DEVICE)

    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint is not a dictionary.")

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "The checkpoint does not contain 'model_state_dict'. "
            "Check that this is the best_multiresolution_model.pth "
            "checkpoint created by the training script."
        )

    model = MultiResolutionResNet50(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()

    return model, checkpoint


def get_model_and_checkpoint():
    path = Path(st.session_state.checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found at:\n{path}\n\n"
            "Edit the checkpoint path in the sidebar or copy the checkpoint "
            "to the path shown there."
        )
    return load_trained_model(str(path), path.stat().st_mtime)


# ============================================================
# 5. IMAGE PREPARATION AND IMAGE QUALITY DESCRIPTORS
# ============================================================

def prepare_image(image_bytes: bytes) -> tuple[torch.Tensor, tuple[int, int]]:
    with Image.open(io.BytesIO(image_bytes)) as image:
        image = image.convert("RGB")
        original_size = image.size
        tensor = INFERENCE_TRANSFORM(image)
    return tensor.unsqueeze(0), original_size


def image_descriptors(image_bytes: bytes) -> dict[str, Any]:
    with Image.open(io.BytesIO(image_bytes)) as image:
        rgb = image.convert("RGB")
        gray = rgb.convert("L")
        stat = ImageStat.Stat(gray)
        arr = np.asarray(gray, dtype=np.float32)

        if arr.shape[0] >= 3 and arr.shape[1] >= 3:
            lap = (
                -4 * arr[1:-1, 1:-1]
                + arr[:-2, 1:-1]
                + arr[2:, 1:-1]
                + arr[1:-1, :-2]
                + arr[1:-1, 2:]
            )
            sharpness_proxy = float(lap.var())
        else:
            sharpness_proxy = 0.0

        return {
            "width": int(rgb.width),
            "height": int(rgb.height),
            "brightness_mean": round(float(stat.mean[0]), 2),
            "contrast_sd": round(float(stat.stddev[0]), 2),
            "sharpness_proxy": round(sharpness_proxy, 2),
        }


def add_or_update_image(field_number: int, level: str, uploaded_file) -> None:
    if uploaded_file is None:
        return

    key = f"field_{field_number}_{level}"
    image_bytes = uploaded_file.getvalue()

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.verify()
        descriptors = image_descriptors(image_bytes)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"Could not read {uploaded_file.name}: {exc}")
        return

    old = st.session_state.images.get(key)
    if old is None or old["image_bytes"] != image_bytes:
        st.session_state.images[key] = {
            "filename": uploaded_file.name,
            "image_bytes": image_bytes,
            "descriptors": descriptors,
            "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        # Any change to an input invalidates all previous model outputs.
        st.session_state.ai_results = None
        st.session_state.report_text = ""


def delete_image(key: str) -> None:
    st.session_state.images.pop(key, None)
    st.session_state.ai_results = None
    st.session_state.report_text = ""
    st.session_state.upload_version += 1


def missing_model_inputs() -> list[str]:
    missing = []
    for field_number in FIELD_NUMBERS:
        for level in LEVELS:
            key = f"field_{field_number}_{level}"
            if key not in st.session_state.images:
                missing.append(key)
    return missing


def all_model_inputs_present() -> bool:
    return len(missing_model_inputs()) == 0


# ============================================================
# 6. RUN MODEL INFERENCE
# ============================================================

def predict_one_field(model, field_number: int) -> dict[str, Any]:
    tensors = []
    input_details = []

    for level in LEVELS:
        key = f"field_{field_number}_{level}"
        item = st.session_state.images[key]
        tensor, original_size = prepare_image(item["image_bytes"])
        tensors.append(tensor.to(DEVICE))
        input_details.append({
            "level": level,
            "filename": item["filename"],
            "original_width": original_size[0],
            "original_height": original_size[1],
            "model_input_size": f"{PATCH_SIZE} x {PATCH_SIZE}",
        })

    model.eval()
    with torch.inference_mode():
        logits = model(tensors[0], tensors[1], tensors[2])

        if tuple(logits.shape) != (1, 2):
            raise RuntimeError(
                f"Unexpected model output shape {tuple(logits.shape)}; expected (1, 2)."
            )

        scores = torch.softmax(logits.float(), dim=1)[0]

    predicted_id = int(torch.argmax(scores).item())

    return {
        "field_number": field_number,
        "predicted_class_id": predicted_id,
        "predicted_class": CLASS_NAMES[predicted_id],
        "softmax_scores": {
            "TNBC": float(scores[0].item()),
            "Luminal": float(scores[1].item()),
        },
        "inputs": input_details,
    }


def run_case_inference() -> None:
    if not all_model_inputs_present():
        st.error(
            "Inference requires six images: Level 0, Level 1 and Level 2 "
            "for each of the two fields."
        )
        return

    if not st.session_state.level_input_acknowledged:
        st.error(
            "Please confirm that the six inputs are correctly matched "
            "Level 0/1/2 images prepared in accordance with the model's "
            "training pipeline. Do not use arbitrary magnifications or "
            "duplicate/resized copies of one image."
        )
        return

    if not st.session_state.research_use_acknowledged:
        st.error("Please acknowledge the research-only use notice.")
        return

    try:
        with st.spinner("Loading MultiResolutionResNet50 checkpoint..."):
            model, checkpoint = get_model_and_checkpoint()

        results = []
        with st.spinner("Running model inference for the two fields..."):
            for field_number in FIELD_NUMBERS:
                results.append(predict_one_field(model, field_number))

        st.session_state.ai_results = {
            "architecture": "MultiResolutionResNet50",
            "checkpoint": Path(st.session_state.checkpoint_path).name,
            "device": str(DEVICE),
            "checkpoint_fold": checkpoint.get("fold", "Not recorded"),
            "checkpoint_epoch": checkpoint.get("epoch", "Not recorded"),
            "best_validation_auc": checkpoint.get("best_val_auc"),
            "inference_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "fields": results,
            "interpretation_note": (
                "Field-level model outputs only. No combined case-level "
                "diagnosis has been generated."
            ),
        }
        st.session_state.report_text = ""
        st.success("Model inference completed for both fields.")

    except Exception as exc:
        st.session_state.ai_results = None
        st.error(f"Model inference failed: {exc}")
        st.exception(exc)


# ============================================================
# 7. REPORT AND SAVE UTILITIES
# ============================================================

def serialisable_case() -> dict[str, Any]:
    case = dict(st.session_state.case)
    fields = []

    for field_number in FIELD_NUMBERS:
        field_info = {
            "field_number": field_number,
            "source": st.session_state.field_metadata[field_number]["source"],
            "objective_magnification": st.session_state.field_metadata[field_number]["magnification"],
            "levels": [],
        }

        for level in LEVELS:
            key = f"field_{field_number}_{level}"
            item = st.session_state.images.get(key)
            if item:
                field_info["levels"].append({
                    "level": level,
                    "filename": item["filename"],
                    "descriptors": item["descriptors"],
                    "uploaded_at": item["uploaded_at"],
                })
            else:
                field_info["levels"].append({
                    "level": level,
                    "uploaded": False,
                })

        fields.append(field_info)

    return {
        "application": APP_NAME,
        "application_version": APP_VERSION,
        "case": case,
        "microscope_fields": fields,
        "model": st.session_state.ai_results,
        "pathologist_review": {
            "reviewer_code": st.session_state.reviewer_code,
            "review_status": st.session_state.review_status,
            "agreement_with_model": st.session_state.review_agreement,
            "professional_interpretation": st.session_state.pathologist_interpretation,
            "review_notes": st.session_state.review_notes,
        },
        "safety_notice": SAFETY_TEXT,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def build_report() -> str:
    case = st.session_state.case
    data = serialisable_case()
    lines = [
        "AI-PathBC - CASE REVIEW REPORT",
        "=" * 54,
        f"Case ID: {case['case_id']}",
        f"Created (UTC): {case['created_at']}",
        "",
        "CASE INFORMATION",
        "-" * 54,
        f"Coded patient ID: {case.get('patient_code') or 'Not entered'}",
        f"Age: {case.get('age') if case.get('age') is not None else 'Not entered'}",
        f"Specimen type: {case.get('specimen_type', '')}",
        f"Specimen site: {case.get('specimen_site') or 'Not entered'}",
        f"Clinical notes: {case.get('clinical_notes') or 'Not entered'}",
        "",
        "IMAGE INPUTS",
        "-" * 54,
    ]

    for field in data["microscope_fields"]:
        lines.append(
            f"Field {field['field_number']} | Source: {field['source']} | "
            f"Objective magnification recorded: {field['objective_magnification']}"
        )
        for level in field["levels"]:
            if "filename" in level:
                lines.append(f"  {level['level']}: {level['filename']}")
            else:
                lines.append(f"  {level['level']}: Not uploaded")

    lines.extend(["", "AI MODEL ANALYSIS", "-" * 54])

    results = st.session_state.ai_results
    if results:
        lines.extend([
            f"Architecture: {results['architecture']}",
            f"Checkpoint: {results['checkpoint']}",
            f"Device: {results['device']}",
            f"Fold: {results['checkpoint_fold']}",
            f"Epoch: {results['checkpoint_epoch']}",
        ])
        for result in results["fields"]:
            scores = result["softmax_scores"]
            lines.extend([
                f"Field {result['field_number']} predicted class: {result['predicted_class']}",
                f"  TNBC softmax score: {scores['TNBC']:.6f}",
                f"  Luminal softmax score: {scores['Luminal']:.6f}",
            ])
        lines.append(
            "Scores are model softmax outputs, not calibrated clinical probabilities."
        )
        lines.append(
            "Field-level outputs are reported separately; no case-level aggregation was performed."
        )
    else:
        lines.append("No model inference has been run for this case.")

    lines.extend([
        "",
        "PATHOLOGIST REVIEW",
        "-" * 54,
        f"Reviewer code: {st.session_state.reviewer_code or 'Not entered'}",
        f"Review status: {st.session_state.review_status}",
        f"Agreement with model: {st.session_state.review_agreement}",
        "Professional interpretation:",
        st.session_state.pathologist_interpretation or "Not entered",
        "",
        "Review notes:",
        st.session_state.review_notes or "None",
        "",
        "SAFETY AND LIMITATIONS",
        "-" * 54,
        SAFETY_TEXT,
        "Model predictions are research outputs and must not be used as a diagnosis.",
        "Final interpretation remains the responsibility of a qualified pathologist.",
    ])
    return "\n".join(lines)


def save_case_locally() -> Path:
    case_id = st.session_state.case["case_id"]
    folder = SAVE_DIR / case_id
    image_folder = folder / "images"
    image_folder.mkdir(parents=True, exist_ok=True)

    for key, item in st.session_state.images.items():
        safe_name = "".join(
            c if c.isalnum() or c in "._-" else "_"
            for c in item["filename"]
        )
        (image_folder / f"{key}_{safe_name}").write_bytes(item["image_bytes"])

    data = serialisable_case()
    (folder / "case_record.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    report = st.session_state.report_text or build_report()
    (folder / "case_report.txt").write_text(report, encoding="utf-8")
    st.session_state.saved_folder = str(folder.resolve())
    return folder


# ============================================================
# 8. SIDEBAR NAVIGATION AND MODEL STATUS
# ============================================================

PAGES = [
    "Home",
    "1. Case Registration",
    "2. Image Acquisition",
    "3. Image Review",
    "4. AI Model Analysis",
    "5. Pathologist Review",
    "6. Report Generation",
    "7. Save and Export",
]

if "active_page" not in st.session_state:
    st.session_state.active_page = "Home"

with st.sidebar:
    st.title("AI-PathBC")
    st.caption(APP_VERSION)
    st.markdown("---")

    st.subheader("Navigation")
    for page in PAGES:
        if st.button(
            page,
            key=f"nav_{page}",
            use_container_width=True,
            type="primary" if st.session_state.active_page == page else "secondary",
        ):
            st.session_state.active_page = page
            st.rerun()

    st.markdown("---")
    st.subheader("Model checkpoint")
    st.text_input(
        "Full path to best_multiresolution_model.pth",
        key="checkpoint_path",
        help="Edit this path if the checkpoint is stored elsewhere.",
    )

    checkpoint_path = Path(st.session_state.checkpoint_path).expanduser()
    if checkpoint_path.is_file():
        st.success("Checkpoint file found")
    else:
        st.error("Checkpoint file not found")

    st.caption(f"Device: {DEVICE}")
    st.markdown("---")
    st.write(f"Case: {st.session_state.case['case_id']}")
    st.write(f"Images uploaded: {len(st.session_state.images)} / 6")

    st.warning(
        "Research prototype only. Microscope-image use requires validation. "
        "Do not use outputs for clinical decisions."
    )


# ============================================================
# 9. APPLICATION HEADER
# ============================================================

st.title("AI-PathBC")
st.subheader("Multiresolution breast histopathology analysis")
st.caption(
    "Streamlit research prototype | MultiResolutionResNet50 | "
    "Pathologist-supervised workflow"
)
st.info(SAFETY_TEXT)


# ============================================================
# 10. HOME DASHBOARD
# ============================================================

if st.session_state.active_page == "Home":
    st.header("Home Dashboard")

    c1, c2, c3 = st.columns(3)
    c1.metric("Current case", st.session_state.case["case_id"])
    c2.metric("Images uploaded", f"{len(st.session_state.images)} / 6")
    c3.metric("AI model", "Checkpoint found" if Path(st.session_state.checkpoint_path).is_file() else "Not found")

    st.markdown("### Demonstration workflow")
    for title, description in [
        ("1. Case registration", "Enter coded patient and specimen information."),
        ("2. Image acquisition", "Upload two fields, each with Level 0, Level 1 and Level 2 inputs."),
        ("3. Image review", "Inspect image previews and record image-quality observations."),
        ("4. AI model analysis", "Load the trained checkpoint and run field-level classification."),
        ("5. Pathologist review", "Review model outputs and enter independent professional interpretation."),
        ("6. Report generation", "Generate and edit the case report."),
        ("7. Save and export", "Save images and case information locally; download JSON and TXT."),
    ]:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(description)

    st.markdown("---")
    st.subheader("Start a fresh demonstration case")
    confirm = st.checkbox(
        "I understand that starting a new case clears the current unsaved session data."
    )
    if st.button("Start new case", disabled=not confirm, type="primary"):
        reset_case()
        st.session_state.active_page = "1. Case Registration"
        st.rerun()


# ============================================================
# 11. CASE REGISTRATION
# ============================================================

elif st.session_state.active_page == "1. Case Registration":
    st.header("1. Case Registration")
    st.info("Use fictional or coded/de-identified information only.")

    case = st.session_state.case

    with st.form("registration_form"):
        st.text_input("Case ID", value=case["case_id"], disabled=True)
        patient_code = st.text_input(
            "Coded patient ID *",
            value=case.get("patient_code", ""),
            placeholder="e.g. UCH-BC-001",
        )
        age_value = st.number_input(
            "Age (years)",
            min_value=0,
            max_value=120,
            value=int(case["age"] or 0),
        )
        specimen_types = [
            "Core needle biopsy",
            "Excision biopsy",
            "Mastectomy",
            "Other",
        ]
        specimen_type = st.selectbox(
            "Specimen type",
            specimen_types,
            index=specimen_types.index(case.get("specimen_type", "Core needle biopsy")),
        )
        specimen_site = st.text_input(
            "Specimen site / laterality",
            value=case.get("specimen_site", ""),
        )
        clinical_notes = st.text_area(
            "Relevant clinical information (optional)",
            value=case.get("clinical_notes", ""),
        )
        submit = st.form_submit_button("Save case details", type="primary")

    if submit:
        if not patient_code.strip():
            st.error("Enter a coded patient ID.")
        else:
            st.session_state.case.update({
                "patient_code": patient_code.strip(),
                "age": int(age_value) if age_value > 0 else None,
                "specimen_type": specimen_type,
                "specimen_site": specimen_site.strip(),
                "clinical_notes": clinical_notes.strip(),
            })
            st.success("Case information saved.")


# ============================================================
# 12. IMAGE ACQUISITION
# ============================================================

elif st.session_state.active_page == "2. Image Acquisition":
    st.header("2. Image Acquisition")
    st.write(
        "For each field, upload the three corresponding model inputs: "
        "Level 0, Level 1 and Level 2."
    )

    st.warning(
        "Important: Level 0/1/2 refer to the three input levels used by your "
        "trained multiresolution model. They are not interchangeable with "
        "arbitrary 4x/10x/40x objective magnifications. Do not duplicate one "
        "image or resize one image three times to create these inputs."
    )

    for field_number in FIELD_NUMBERS:
        with st.container(border=True):
            st.subheader(f"Microscope / tissue field {field_number}")

            col_meta1, col_meta2 = st.columns(2)
            with col_meta1:
                source = st.selectbox(
                    f"Image source — Field {field_number}",
                    [
                        "Microscope camera",
                        "Smartphone microscope adapter",
                        "WSI-derived image patches",
                        "Other",
                    ],
                    index=[
                        "Microscope camera",
                        "Smartphone microscope adapter",
                        "WSI-derived image patches",
                        "Other",
                    ].index(st.session_state.field_metadata[field_number]["source"]),
                    key=f"source_{field_number}",
                )
                st.session_state.field_metadata[field_number]["source"] = source

            with col_meta2:
                magnifications = [
                    "Unknown / not recorded", "4x", "10x", "20x", "40x", "60x", "100x"
                ]
                current_mag = st.session_state.field_metadata[field_number]["magnification"]
                mag = st.selectbox(
                    f"Objective magnification — Field {field_number}",
                    magnifications,
                    index=magnifications.index(current_mag) if current_mag in magnifications else 0,
                    key=f"mag_{field_number}",
                )
                st.session_state.field_metadata[field_number]["magnification"] = mag

            cols = st.columns(3)
            for idx, level in enumerate(LEVELS):
                key = f"field_{field_number}_{level}"
                uploader_key = f"upload_{key}_{st.session_state.upload_version}"

                with cols[idx]:
                    st.markdown(f"**{level.replace('level', 'Level ')}**")
                    uploaded = st.file_uploader(
                        f"Upload {level} image",
                        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
                        key=uploader_key,
                    )
                    if uploaded is not None:
                        add_or_update_image(field_number, level, uploaded)

                    stored = st.session_state.images.get(key)
                    if stored:
                        st.image(
                            stored["image_bytes"],
                            caption=stored["filename"],
                            use_container_width=True,
                        )
                        d = stored["descriptors"]
                        st.caption(f"{d['width']} × {d['height']} px")
                        if st.button(
                            f"Delete {level}",
                            key=f"delete_{key}_{st.session_state.upload_version}",
                        ):
                            delete_image(key)
                            st.rerun()
                    else:
                        st.caption("No image uploaded.")

            count = sum(
                1
                for level in LEVELS
                if f"field_{field_number}_{level}" in st.session_state.images
            )
            st.progress(count / 3, text=f"{count} of 3 model inputs uploaded for Field {field_number}")

            if st.button(
                f"Remove all images from Field {field_number}",
                key=f"clear_field_{field_number}",
            ):
                for level in LEVELS:
                    delete_image(f"field_{field_number}_{level}")
                st.rerun()


# ============================================================
# 13. IMAGE REVIEW
# ============================================================

elif st.session_state.active_page == "3. Image Review":
    st.header("3. Image Review")
    st.caption(
        "Basic image descriptors are technical observations only; they are not "
        "a validated histopathology image-quality classifier."
    )

    if not st.session_state.images:
        st.info("No images uploaded yet.")
    else:
        for field_number in FIELD_NUMBERS:
            st.subheader(f"Field {field_number}")
            cols = st.columns(3)
            for idx, level in enumerate(LEVELS):
                key = f"field_{field_number}_{level}"
                item = st.session_state.images.get(key)
                with cols[idx]:
                    st.markdown(f"**{level.replace('level', 'Level ')}**")
                    if item:
                        st.image(item["image_bytes"], use_container_width=True)
                        st.caption(item["filename"])
                        st.write(item["descriptors"])
                    else:
                        st.warning("Image missing.")

    st.markdown("---")
    st.subheader("Human image-review checklist")
    for item in [
        "Tissue region is visible.",
        "Image focus is suitable for the intended review.",
        "Illumination is reasonably even.",
        "No severe artefact obscures the region.",
        "The three input levels represent corresponding tissue regions.",
        "The image inputs follow the model's training data preparation procedure.",
    ]:
        st.checkbox(item, key=f"reviewcheck_{item}")


# ============================================================
# 14. AI MODEL ANALYSIS
# ============================================================

elif st.session_state.active_page == "4. AI Model Analysis":
    st.header("4. AI Model Analysis")

    model_path = Path(st.session_state.checkpoint_path).expanduser()
    if model_path.is_file():
        st.success(f"Checkpoint found: {model_path}")
    else:
        st.error(f"Checkpoint not found: {model_path}")

    st.markdown("### Model configuration")
    st.write(
        "- Architecture: MultiResolutionResNet50\n"
        "- Shared ResNet50 encoder\n"
        "- Three inputs: Level 0, Level 1 and Level 2\n"
        "- Input size: 512 × 512 RGB\n"
        "- Preprocessing: Resize + ToTensor\n"
        "- Normalisation: None\n"
        "- Class 0: TNBC\n"
        "- Class 1: Luminal"
    )

    missing = missing_model_inputs()
    if missing:
        st.warning(
            f"{len(missing)} of the six required inputs are missing. "
            "Complete both fields before running inference."
        )
    else:
        st.success("All six model input images are present.")

    st.markdown("### Required input confirmation")
    st.session_state.level_input_acknowledged = st.checkbox(
        "I confirm that each field has three corresponding Level 0/1/2 images "
        "prepared according to the model's training pipeline. These are not "
        "arbitrary magnifications or copies of one image.",
        value=st.session_state.level_input_acknowledged,
    )
    st.session_state.research_use_acknowledged = st.checkbox(
        "I understand that this model has not been validated for microscope-camera "
        "or smartphone microscope images and that outputs are research-only, not "
        "for diagnosis or clinical decisions.",
        value=st.session_state.research_use_acknowledged,
    )

    if st.button(
        "Run MultiResolutionResNet50 analysis",
        type="primary",
        use_container_width=True,
        disabled=bool(missing) or not model_path.is_file(),
    ):
        run_case_inference()

    if st.session_state.ai_results:
        results = st.session_state.ai_results
        st.markdown("---")
        st.subheader("Model analysis results")

        for result in results["fields"]:
            st.markdown(f"#### Field {result['field_number']}")
            st.write(f"**Model-predicted class:** {result['predicted_class']}")

            score1 = result["softmax_scores"]["TNBC"]
            score2 = result["softmax_scores"]["Luminal"]

            c1, c2 = st.columns(2)
            c1.metric("TNBC softmax score", f"{score1 * 100:.2f}%")
            c2.metric("Luminal softmax score", f"{score2 * 100:.2f}%")

            st.progress(score1, text="TNBC score")
            st.progress(score2, text="Luminal score")

            with st.expander("Images supplied to the model"):
                st.dataframe(
                    pd.DataFrame(result["inputs"]),
                    use_container_width=True,
                    hide_index=True,
                )

        st.info(
            "The outputs above are separate field-level model results. "
            "The application does not average the two fields or generate a "
            "case-level diagnosis. Softmax scores are not calibrated clinical probabilities."
        )

        st.caption(
            f"Checkpoint: {results['checkpoint']} | "
            f"Device: {results['device']} | "
            f"Fold: {results['checkpoint_fold']} | "
            f"Epoch: {results['checkpoint_epoch']}"
        )

    st.markdown("---")
    st.warning(
        "The model was developed using a particular training-image pipeline. "
        "A successful software inference does not establish validity on "
        "microscope-camera or smartphone-acquired fields. Complete technical "
        "and clinical validation before any clinical use."
    )


# ============================================================
# 15. PATHOLOGIST REVIEW
# ============================================================

elif st.session_state.active_page == "5. Pathologist Review":
    st.header("5. Pathologist Review")

    if st.session_state.ai_results:
        st.subheader("AI outputs for review")
        for result in st.session_state.ai_results["fields"]:
            st.write(
                f"**Field {result['field_number']}:** "
                f"{result['predicted_class']} "
                f"(TNBC score {result['softmax_scores']['TNBC']:.3f}; "
                f"Luminal score {result['softmax_scores']['Luminal']:.3f})"
            )
    else:
        st.info("No AI inference result is available for this case.")

    st.text_input("Pathologist / reviewer code", key="reviewer_code")
    st.selectbox(
        "Review status",
        [
            "Not reviewed",
            "Awaiting pathologist review",
            "Reviewed",
            "Further assessment required",
            "Referred / escalated",
        ],
        key="review_status",
    )
    st.selectbox(
        "Pathologist assessment of model output",
        [
            "Not yet assessed",
            "Agree",
            "Partially agree",
            "Disagree",
            "Indeterminate",
            "Not applicable - no model result",
        ],
        key="review_agreement",
    )
    st.text_area(
        "Independent professional interpretation",
        key="pathologist_interpretation",
        height=180,
        placeholder="Enter the pathologist's independent interpretation for the demonstration.",
    )
    st.text_area(
        "Review notes and interface feedback",
        key="review_notes",
        height=120,
        placeholder="Record comments about usability, image quality, model output presentation or workflow.",
    )

    st.caption(
        "The model output does not replace the pathologist's independent interpretation."
    )


# ============================================================
# 16. REPORT GENERATION
# ============================================================

elif st.session_state.active_page == "6. Report Generation":
    st.header("6. Report Generation")

    if st.button("Generate / refresh case report", type="primary"):
        st.session_state.report_text = build_report()
        st.success("Report generated.")

    if not st.session_state.report_text:
        st.info("Generate the report to review and edit it.")
    else:
        edited_report = st.text_area(
            "Edit case report",
            value=st.session_state.report_text,
            height=550,
            key="report_editor",
        )
        if st.button("Save report edits"):
            st.session_state.report_text = edited_report
            st.success("Report edits saved in this session.")

        st.download_button(
            "Download report (TXT)",
            data=st.session_state.report_text,
            file_name=f"{st.session_state.case['case_id']}_report.txt",
            mime="text/plain",
            use_container_width=True,
        )


# ============================================================
# 17. SAVE AND EXPORT
# ============================================================

elif st.session_state.active_page == "7. Save and Export":
    st.header("7. Save and Export")

    st.write(f"**Case ID:** {st.session_state.case['case_id']}")
    st.write(f"**Images uploaded:** {len(st.session_state.images)} / 6")
    st.write(
        f"**AI inference:** {'Completed' if st.session_state.ai_results else 'Not run'}"
    )

    if not st.session_state.report_text:
        st.session_state.report_text = build_report()

    case_json = json.dumps(serialisable_case(), indent=2, ensure_ascii=False)

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download case data (JSON)",
            data=case_json,
            file_name=f"{st.session_state.case['case_id']}_case.json",
            mime="application/json",
            use_container_width=True,
        )
    with col2:
        st.download_button(
            "Download report (TXT)",
            data=st.session_state.report_text,
            file_name=f"{st.session_state.case['case_id']}_report.txt",
            mime="text/plain",
            use_container_width=True,
        )

    if st.button("Save case, images and report to this computer", type="primary"):
        try:
            folder = save_case_locally()
            st.success(f"Case saved to: {folder.resolve()}")
        except OSError as exc:
            st.error(f"Could not save case: {exc}")

    if st.session_state.saved_folder:
        st.caption(f"Last saved folder: {st.session_state.saved_folder}")

    st.markdown("---")
    st.subheader("Delete / restart")
    confirm = st.checkbox(
        "I understand that clearing the current case removes its unsaved data from this session."
    )
    if st.button("Clear current case and start again", disabled=not confirm):
        reset_case()
        st.session_state.active_page = "Home"
        st.rerun()


# ============================================================
# 18. FOOTER
# ============================================================

st.markdown("---")
st.caption(
    f"{APP_NAME} | {APP_VERSION} | "
    "Research prototype only | AI output requires pathologist oversight"
)
