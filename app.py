import streamlit as st
from ultralytics import YOLO
from PIL import Image
import math

st.title("🦴 Human Pose Detection")

st.write(
    "Detect human pose and classify it as "
    "Standing, Sitting, Reclining, Lying or Sleeping."
)

model = YOLO("yolov8n-pose.pt")


def distance(a, b):
    return math.sqrt(
        (a[0] - b[0]) ** 2 +
        (a[1] - b[1]) ** 2
    )


def calculate_angle(a, b, c):
    angle = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0])
        - math.atan2(a[1] - b[1], a[0] - b[0])
    )

    angle = abs(angle)

    if angle > 180:
        angle = 360 - angle

    return angle


def classify_pose(person):

    nose = person[0]

    left_shoulder = person[5]
    right_shoulder = person[6]

    left_hip = person[11]
    right_hip = person[12]

    left_knee = person[13]
    right_knee = person[14]

    left_ankle = person[15]
    right_ankle = person[16]

    # Center points
    shoulder = (
        (left_shoulder[0] + right_shoulder[0]) / 2,
        (left_shoulder[1] + right_shoulder[1]) / 2
    )

    hip = (
        (left_hip[0] + right_hip[0]) / 2,
        (left_hip[1] + right_hip[1]) / 2
    )

    knee_angle_left = calculate_angle(
        left_hip,
        left_knee,
        left_ankle
    )

    knee_angle_right = calculate_angle(
        right_hip,
        right_knee,
        right_ankle
    )

    knee_angle = (
        knee_angle_left + knee_angle_right
    ) / 2

    # Body orientation
    body_width = distance(shoulder, hip)
    horizontal_distance = abs(shoulder[0] - hip[0])
    vertical_distance = abs(shoulder[1] - hip[1])

    # Horizontal body
    if horizontal_distance > vertical_distance:

        # Head close to shoulder/upper body
        head_distance = distance(nose, shoulder)

        if head_distance < body_width * 1.5:
            return "😴 Sleeping"

        return "🛌 Lying"

    # Mostly vertical body
    else:

        if knee_angle > 155:
            return "🧍 Standing"

        elif knee_angle < 120:
            return "🪑 Sitting"

        else:
            return "🛋️ Reclining"


def detect_pose(image):

    results = model(image)

    output = results[0].plot()

    pose_status = []

    if results[0].keypoints is not None:

        keypoints = results[0].keypoints.xy.cpu().numpy()

        for person in keypoints:

            pose = classify_pose(person)

            pose_status.append(pose)

    return output, pose_status


# -------------------------
# Upload Image
# -------------------------

st.subheader("📁 Upload Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.subheader("Original Image")
    st.image(image)

    output, pose_status = detect_pose(image)

    st.subheader("🦴 Detected Human Pose")
    st.image(output, channels="BGR")

    st.subheader("📊 Pose Result")

    for pose in pose_status:
        st.write(pose)


# -------------------------
# Webcam
# -------------------------

st.subheader("📷 Webcam Pose Detection")

camera_image = st.camera_input(
    "Take a picture"
)

if camera_image is not None:

    image = Image.open(camera_image)

    output, pose_status = detect_pose(image)

    st.subheader("🦴 Webcam Pose")
    st.image(output, channels="BGR")

    st.subheader("📊 Pose Result")

    for pose in pose_status:
        st.write(pose)