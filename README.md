Module 5–6 — Motion Tracking and Real-Time Object Tracking Systems
1. Overview

This repository contains the complete implementation and documentation for Modules 5 and 6 of CSc 8830: Computer Vision. The objective of this assignment is to study motion tracking concepts and implement multiple versions of a real-time object tracking system. The assignment includes both theoretical understanding and practical real-time tracking implementations. All implemented systems are developed in Python using OpenCV and NumPy, with support for marker-based detection and segmentation-based tracking.

2. Methodology

This project implements three different real-time object tracking systems. The first system uses fiducial markers, such as QR codes, AprilTags, or ArUco markers, to detect and track objects in real time using camera input. The second system performs marker-less object tracking, where tracking is achieved without using any predefined visual markers and instead relies on classical computer vision features and motion estimation. The third system uses SAM2-based segmentation, where segmentation is generated offline and stored as an NPZ file. This segmentation output is then utilized during real-time execution to demonstrate segmentation-assisted tracking.

Each tracking method operates independently, and their performances are compared to demonstrate the differences between marker-based, marker-less, and segmentation-assisted tracking strategies.

3. Requirements and Setup

This project requires Python version 3.7 or higher. The use of a virtual environment is recommended to ensure consistent dependency management across systems.

To install dependencies, a virtual environment must be created and activated, followed by installation of the required packages using the provided requirements.txt file.

4. Running the Application

After installing all dependencies, each tracking system can be executed as an independent Python script. The real-time tracking systems access the system webcam and visualize tracking results directly in OpenCV display windows. For the segmentation-based tracker, the precomputed NPZ segmentation file is loaded at runtime and used for real-time visualization.

A complete screen-recorded demonstration of all three tracking systems is created and submitted as part of the assignment requirements.

5. Assignment Tasks Covered

This implementation fully satisfies all requirements of Assignments 5 and 6. The project includes three fully functional real-time tracking systems: one using fiducial markers, one using marker-less tracking, and one using SAM2-based segmentation from offline-generated data. The behavior, accuracy, and robustness of each method are demonstrated and compared during real-time execution.

6. Output and Results

The outputs of the real-time tracking systems are visualized directly through the webcam feed in OpenCV display windows. Tracking results include visual overlays of detected markers, bounding boxes, motion trajectories, and segmentation-based object regions. Any additional saved outputs, such as recorded frames or segmentation files, are stored within the project directory structure for review.

7. Submission Compliance

All source code for this assignment is maintained in a GitHub repository, and the GitHub link is included in the final PDF submission. A complete screen-recorded demonstration of the working tracking systems is provided as part of the submission. All required written derivations are digitally typed or scanned using proper scanner applications and appended to the final PDF document. Camera photographs of handwritten worksheets are not included. All external references used in the report are properly cited in accordance with academic standards, fully satisfying the course submission requirements.