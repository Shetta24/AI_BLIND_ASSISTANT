
class RiskAssessment:

    # COCO classes that may represent physical obstacles.
    # These are candidates for attention, not confirmed hazards.

    OBSTACLE_CANDIDATES = {
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "bus",
        "truck",
        "bench",
        "backpack",
        "suitcase",
        "chair",
        "couch",
        "dining table",
        "bed",
        "potted plant"
    }

    def __init__(
        self,
        min_confidence=0.45,
        medium_area_ratio=0.04,
        high_area_ratio=0.12
    ):

        self.min_confidence = min_confidence

        self.medium_area_ratio = medium_area_ratio

        self.high_area_ratio = high_area_ratio

        print("Risk Assessment initialized!")

    def assess(
        self,
        detection,
        frame_width,
        frame_height
    ):

        # ---------------------------------
        # 1. Extract detection information
        # ---------------------------------

        class_name = str(
            detection.get("class_name", "")
        ).lower()

        confidence = float(
            detection.get("confidence", 0)
        )

        direction = str(
            detection.get("direction", "UNKNOWN")
        ).upper()

        bbox = detection.get("bbox_xyxy", [])

        # ---------------------------------
        # 2. Calculate bounding box area
        # ---------------------------------

        area_ratio = 0.0

        if len(bbox) == 4:

            x1, y1, x2, y2 = map(float, bbox)

            x1 = max(0, min(x1, frame_width))
            x2 = max(0, min(x2, frame_width))

            y1 = max(0, min(y1, frame_height))
            y2 = max(0, min(y2, frame_height))

            box_width = max(0, x2 - x1)
            box_height = max(0, y2 - y1)

            frame_area = frame_width * frame_height

            if frame_area > 0:

                area_ratio = (
                    box_width * box_height
                ) / frame_area

        # ---------------------------------
        # 3. Identify obstacle candidate
        # ---------------------------------

        is_obstacle_candidate = (
            class_name in self.OBSTACLE_CANDIDATES
        )

        # ---------------------------------
        # 4. Initialize assessment
        # ---------------------------------

        priority = "UNASSESSED"

        reason = "INSUFFICIENT_INFORMATION"

        message = (
            "Object detected. Assessment unavailable."
        )

        # ---------------------------------
        # 5. Confidence check
        # ---------------------------------

        if confidence < self.min_confidence:

            priority = "UNASSESSED"

            reason = "LOW_DETECTION_CONFIDENCE"

            message = (
                "Detection confidence is too low "
                "for a reliable attention assessment."
            )

        # ---------------------------------
        # 6. Obstacle candidate check
        # ---------------------------------

        elif not is_obstacle_candidate:

            priority = "LOW"

            reason = "NOT_IN_CONFIGURED_OBSTACLE_CANDIDATES"

            message = (
                "Object detected. Obstacle status "
                "has not been established."
            )

        # ---------------------------------
        # 7. Preliminary attention assessment
        # ---------------------------------

        elif (
            direction == "CENTER"
            and area_ratio >= self.high_area_ratio
        ):

            priority = "HIGH"

            reason = (
                "CENTER_POSITION_AND_LARGE_IMAGE_FOOTPRINT"
            )

            message = (
                "Potential obstacle candidate occupies "
                "a large central image area. "
                "Pay attention. Distance is unvalidated."
            )

        elif (
            direction == "CENTER"
            or area_ratio >= self.medium_area_ratio
        ):

            priority = "MEDIUM"

            reason = (
                "CENTER_POSITION_OR_MODERATE_IMAGE_FOOTPRINT"
            )

            message = (
                "Potential obstacle candidate detected. "
                "Monitor surroundings. "
                "Distance is unvalidated."
            )

        else:

            priority = "LOW"

            reason = (
                "OBSTACLE_CANDIDATE_OUTSIDE_HIGH_PRIORITY_ZONE"
            )

            message = (
                "Potential obstacle candidate detected "
                "outside the central high-priority conditions."
            )

        # ---------------------------------
        # 8. Return assessment
        # ---------------------------------

        return {

            "is_obstacle_candidate": (
                is_obstacle_candidate
            ),

            "attention_priority": priority,

            # Real risk is not validated yet
            "risk_level": "UNKNOWN",

            "risk_status": (
                "NOT_VALIDATED"
            ),

            "assessment_reason": reason,

            "warning_message": message,

            "bbox_area_ratio": round(
                area_ratio, 4
            )

        }
