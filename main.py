import hashlib
import json
import math
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


app = FastAPI()


REQUIRED_FILES = [
    "README.md",
    "training_manifest.json",
    "evaluation.json",
    "inventory.json",
    "adapter_model.safetensors",
    "adapter_config.json",
]

UNSAFE_EXTENSIONS = {".bin", ".pt", ".pth", ".pkl", ".pickle"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compact_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def utf8_key(value: str) -> bytes:
    return value.encode("utf-8")


def is_safe_integer(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value > 0
        and value <= 9007199254740991
    )


def is_nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def is_finite_unit(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and 0 <= float(value) <= 1
    )


def add_violation(violations: set[str], code: str) -> None:
    violations.add(code)


def valid_hex40(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    if len(value) != 40:
        return False

    return all(
        c in "0123456789abcdef"
        for c in value
    )


def parse_json_file(
    files: dict[str, str],
    name: str,
    violations: set[str],
):
    if name not in files:
        add_violation(violations, f"MISSING_FILE:{name}")
        return None

    raw = files[name]

    if not isinstance(raw, str):
        add_violation(violations, f"INVALID_FILE:{name}")
        return None

    try:
        return json.loads(raw)
    except Exception:
        add_violation(violations, f"INVALID_JSON:{name}")
        return None


def parse_policy(body: dict[str, Any], violations: set[str]):
    policy = body.get("policy")

    if not isinstance(policy, dict):
        add_violation(violations, "INVALID_POLICY")
        return None

    required_slices = policy.get("requiredSlices")
    license_value = policy.get("license")
    intended_use = policy.get("intendedUse")
    limitations = policy.get("limitations")

    valid = True

    if (
        not isinstance(required_slices, list)
        or len(required_slices) == 0
        or any(not is_nonempty_string(x) for x in required_slices)
        or len(set(required_slices)) != len(required_slices)
    ):
        valid = False

    if not is_nonempty_string(license_value):
        valid = False

    if not is_nonempty_string(intended_use):
        valid = False

    if not is_nonempty_string(limitations):
        valid = False

    if not valid:
        add_violation(violations, "INVALID_POLICY")
        return None

    return {
        "requiredSlices": required_slices,
        "license": license_value,
        "intendedUse": intended_use,
        "limitations": limitations,
    }


def verify_inventory(
    files: dict[str, str],
    inventory: Any,
    violations: set[str],
):
    if not isinstance(inventory, list):
        add_violation(violations, "INVALID_JSON:inventory.json")
        return None

    recomputed = []

    for filename in sorted(
        (name for name in files if name != "inventory.json"),
        key=utf8_key,
    ):
        raw = files[filename]

        if not isinstance(raw, str):
            add_violation(
                violations,
                f"INVALID_FILE:{filename}",
            )
            continue

        data = raw.encode("utf-8")

        recomputed.append(
            {
                "name": filename,
                "bytes": len(data),
                "sha256": sha256_bytes(data),
            }
        )

    valid_inventory = True

    if inventory != recomputed:
        valid_inventory = False
        add_violation(
            violations,
            "INVENTORY_MISMATCH",
        )

    inventory_digest = sha256_bytes(
        compact_json(recomputed)
    )

    listed_names = set()

    for entry in inventory:
        if isinstance(entry, dict) and "name" in entry:
            listed_names.add(entry["name"])

    actual_names = {
        name for name in files
        if name != "inventory.json"
    }

    if listed_names != actual_names:
        add_violation(
            violations,
            "UNTRACKED_FILE",
        )

    return inventory_digest


def verify_adapter_config(
    config: Any,
    violations: set[str],
):
    if not isinstance(config, dict):
        add_violation(
            violations,
            "INVALID_ADAPTER_CONFIG",
        )
        return

    r = config.get("r")
    targets = config.get("target_modules")

    if not is_safe_integer(r):
        add_violation(
            violations,
            "INVALID_ADAPTER_CONFIG",
        )

    if (
        not isinstance(targets, list)
        or len(targets) == 0
        or any(not is_nonempty_string(x) for x in targets)
        or len(set(targets)) != len(targets)
    ):
        add_violation(
            violations,
            "INVALID_ADAPTER_CONFIG",
        )


def verify_training_manifest(
    manifest: Any,
    violations: set[str],
):
    if not isinstance(manifest, dict):
        add_violation(
            violations,
            "INVALID_TRAINING_MANIFEST",
        )
        return

    required = [
        "task",
        "datasetDigest",
        "codeDigest",
        "trainingConfigDigest",
        "modelArtifactDigest",
        "evaluationArtifactDigest",
    ]

    if not valid_hex40(manifest.get("baseRevision")):
        add_violation(
            violations,
            "MUTABLE_BASE_REVISION",
        )

    for field in required:
        if not is_nonempty_string(manifest.get(field)):
            add_violation(
                violations,
                f"MISSING_MANIFEST_FIELD:{field}",
            )


def verify_evaluation(
    evaluation: Any,
    expected_model_digest: str,
    required_slices: list[str],
    violations: set[str],
):
    if not isinstance(evaluation, dict):
        add_violation(
            violations,
            "INVALID_EVALUATION",
        )
        return

    actual_model_digest = evaluation.get("modelArtifactDigest")

    if actual_model_digest != expected_model_digest:
        add_violation(
            violations,
            "MODEL_ARTIFACT_MISMATCH",
        )

    aggregate = evaluation.get("aggregate")

    if not is_finite_unit(aggregate):
        add_violation(
            violations,
            "INVALID_AGGREGATE",
        )

    slices = evaluation.get("slices")

    if not isinstance(slices, dict):
        for name in required_slices:
            add_violation(
                violations,
                f"MISSING_SLICE:{name}",
            )
        return

    for name in required_slices:
        if name not in slices:
            add_violation(
                violations,
                f"MISSING_SLICE:{name}",
            )
            continue

        if not is_finite_unit(slices[name]):
            add_violation(
                violations,
                f"SLICE_RANGE:{name}",
            )


def find_model_card_markers(readme: str):
    prefix = '<!-- tds-model-card '

    markers = []

    pos = 0

    while True:
        start = readme.find(prefix, pos)

        if start == -1:
            break

        end = readme.find("-->", start + len(prefix))

        if end == -1:
            markers.append(
                readme[start + len(prefix):]
            )
            break

        payload = readme[
            start + len(prefix):end
        ]

        markers.append(payload)

        pos = end + 3

    return markers


def verify_model_card(
    readme: Any,
    manifest: Any,
    policy: dict[str, Any],
    violations: set[str],
):
    if not isinstance(readme, str):
        add_violation(
            violations,
            "INVALID_FILE:README.md",
        )
        return

    markers = find_model_card_markers(readme)

    if len(markers) == 0:
        add_violation(
            violations,
            "MISSING_MODEL_CARD",
        )
        return

    if len(markers) > 1:
        add_violation(
            violations,
            "MODEL_CARD_COUNT",
        )
        return

    try:
        card = json.loads(markers[0])
    except Exception:
        add_violation(
            violations,
            "INVALID_MODEL_CARD",
        )
        return

    if not isinstance(card, dict):
        add_violation(
            violations,
            "INVALID_MODEL_CARD",
        )
        return

    expected = {
        "task": manifest.get("task"),
        "baseRevision": manifest.get("baseRevision"),
        "datasetDigest": manifest.get("datasetDigest"),
        "modelArtifactDigest": manifest.get("modelArtifactDigest"),
        "license": policy.get("license"),
        "intendedUse": policy.get("intendedUse"),
        "limitations": policy.get("limitations"),
    }

    for key, value in expected.items():
        if card.get(key) != value:
            add_violation(
                violations,
                "MODEL_CARD_MISMATCH",
            )
            break


@app.post("/verify-bundle")
async def verify_bundle(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if "policy" not in body:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if "files" not in body or not isinstance(body["files"], dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    policy_violations: set[str] = set()

    policy = parse_policy(
        body,
        policy_violations,
    )

    if policy is None:
        return JSONResponse(
            content={
                "decision": "reject",
                "violations": sorted(
                    policy_violations,
                    key=utf8_key,
                ),
                "inventoryDigest": "",
            }
        )

    files = body["files"]
    violations: set[str] = set()

    for required in REQUIRED_FILES:
        if required not in files:
            add_violation(
                violations,
                f"MISSING_FILE:{required}",
            )

    inventory_digest = ""

    inventory = parse_json_file(
        files,
        "inventory.json",
        violations,
    )

    if inventory is not None:
        inventory_digest = verify_inventory(
            files,
            inventory,
            violations,
        ) or ""

    for filename in files:
        if not isinstance(filename, str):
            add_violation(
                violations,
                "UNTRACKED_FILE",
            )
            continue

        lower = filename.lower()

        for extension in UNSAFE_EXTENSIONS:
            if lower.endswith(extension):
                add_violation(
                    violations,
                    "UNSAFE_WEIGHTS",
                )
                break

    config = parse_json_file(
        files,
        "adapter_config.json",
        violations,
    )

    if config is not None:
        verify_adapter_config(
            config,
            violations,
        )

    manifest = parse_json_file(
        files,
        "training_manifest.json",
        violations,
    )

    if manifest is not None:
        verify_training_manifest(
            manifest,
            violations,
        )

    model_digest = ""

    if "adapter_model.safetensors" in files:
        model_raw = files["adapter_model.safetensors"]

        if isinstance(model_raw, str):
            model_digest = sha256_bytes(
                model_raw.encode("utf-8")
            )

    evaluation_digest = ""

    if "evaluation.json" in files:
        evaluation_raw = files["evaluation.json"]

        if isinstance(evaluation_raw, str):
            evaluation_digest = sha256_bytes(
                evaluation_raw.encode("utf-8")
            )

    if isinstance(manifest, dict):
        if (
            is_nonempty_string(
                manifest.get("modelArtifactDigest")
            )
            and model_digest
            and manifest.get("modelArtifactDigest")
            != model_digest
        ):
            add_violation(
                violations,
                "MODEL_ARTIFACT_MISMATCH",
            )

        if (
            is_nonempty_string(
                manifest.get("evaluationArtifactDigest")
            )
            and evaluation_digest
            and manifest.get("evaluationArtifactDigest")
            != evaluation_digest
        ):
            add_violation(
                violations,
                "EVALUATION_ARTIFACT_MISMATCH",
            )

    evaluation = parse_json_file(
        files,
        "evaluation.json",
        violations,
    )

    if evaluation is not None:
        expected_model_digest = (
            model_digest
        )

        verify_evaluation(
            evaluation,
            expected_model_digest,
            policy["requiredSlices"],
            violations,
        )

    readme = files.get("README.md")

    verify_model_card(
        readme,
        manifest if isinstance(manifest, dict) else {},
        policy,
        violations,
    )

    sorted_violations = sorted(
        set(violations),
        key=utf8_key,
    )

    decision = (
        "admit"
        if len(sorted_violations) == 0
        else "reject"
    )

    return {
        "decision": decision,
        "violations": sorted_violations,
        "inventoryDigest": inventory_digest,
    }


@app.get("/")
def root():
    return {
        "service": "verify-bundle",
        "status": "ok",
    }
