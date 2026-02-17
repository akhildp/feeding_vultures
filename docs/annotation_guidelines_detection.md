# Detection Annotation Guidelines (Vultures)

## Objective
Create high-quality YOLO detection labels (`class x_center y_center width height`) for vultures in nest-site frames.

## Label Scope
- Label only **visible vultures** (full or partial body).
- Use one bounding box per visible individual.
- Include perched, standing, feeding, and flying vultures if clearly visible.
- Skip uncertain objects (ambiguous silhouettes, heavy blur) and record in QA notes.

## Boxing Rules
- Draw the **tightest box** covering the visible bird pixels.
- Include wings/tail if visible and clearly part of the same individual.
- For partial occlusions, box only visible extent; do not hallucinate hidden body parts.
- If two birds overlap, create separate boxes when separable.
- Minimum box size guideline: avoid boxes smaller than 12x12 px unless unmistakable.

## Edge Cases
- **Motion blur:** annotate when identity as bird is still clear.
- **Shadows:** do not include shadow area in the box.
- **Nest materials/branches:** exclude non-bird objects.
- **Far-background birds:** annotate only if discernible enough for model learning.

## Class Mapping (Initial)
- `0` = vulture

## File Format (YOLO)
Each image has a same-stem `.txt` label file:
- Example image: `frame_0001234.jpg`
- Label file: `frame_0001234.txt`
- One line per bird: `0 0.512500 0.447222 0.083333 0.120370`

Coordinates are normalized to image width/height.

## Quality Control
- Double-annotate 10–15% of frames.
- Run weekly disagreement review for box tightness and missed birds.
- Track these QA metrics:
  - Missed object rate
  - Extra box rate
  - IoU agreement among annotators

## Recommended Tooling
- CVAT or Label Studio with YOLO export.
- Keep a changelog for guideline updates and version tags.
