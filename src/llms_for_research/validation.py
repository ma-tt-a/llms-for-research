VERDICTS = {"warranted", "overclaimed", "contradicted", "insufficient"}
TAGS = {"numerical_inconsistency", "unsupported_generalization", "evidence_missing_or_incomplete",
        "comparison_not_supported", "mismatched_experimental_conditions", "other"}


def validate_prediction(prediction, paper, *, expected_instance_id=None):
    fields = {"instance_id", "verdict", "confidence", "predicted_eids", "issue_tags", "rationale_short"}
    if not isinstance(prediction, dict) or prediction.keys() != fields:
        raise ValueError("Unexpected prediction fields")
    instance = prediction["instance_id"]
    if not isinstance(instance, str) or not instance.strip():
        raise ValueError("Missing instance_id")
    if expected_instance_id is not None and instance != expected_instance_id:
        raise ValueError(f"Expected {expected_instance_id}, received {instance}")
    verdict = prediction["verdict"]
    if not isinstance(verdict, str) or verdict not in VERDICTS:
        raise ValueError(f"Invalid verdict for {instance}")
    confidence = prediction["confidence"]
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        raise ValueError(f"Invalid confidence for {instance}")
    bids = {block["bid"] for block in paper["blocks"]}
    for field, allowed in (("predicted_eids", bids), ("issue_tags", TAGS)):
        values = prediction[field]
        if not isinstance(values, list) or not all(isinstance(v, str) and v in allowed for v in values):
            raise ValueError(f"Invalid {field} for {instance}")
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate values in {field} for {instance}")
    rationale = prediction["rationale_short"]
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError(f"Empty rationale_short for {instance}")
    return prediction
