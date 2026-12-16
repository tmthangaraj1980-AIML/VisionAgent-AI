from tools import detect_objects
from review import review_detection, export_coco

image_path = "uploads/bus.jpg"

result = detect_objects(image_path)

reviewed = []

for detection in result["detections"]:

    print("\nObject:", detection["label"])
    print("Confidence:", detection["confidence"])

    action = input(
        "approve / edit / reject: "
    ).strip().lower()

    corrected_label = None

    if action == "edit":
        corrected_label = input("Correct label: ")

    reviewed.append(
        review_detection(
            detection,
            action,
            corrected_label
        )
    )

coco = export_coco(image_path, reviewed)

print("\nExport successful!")
print("Approved annotations:", len(coco["annotations"]))
print("Saved to outputs/annotations.json")