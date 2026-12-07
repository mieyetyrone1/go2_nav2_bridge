# Open-Vocabulary Visual Servoing & Cognitive Navigation on Unitree Go2

A ROS 2 (Foxy) perception-to-action framework enabling a **Unitree Go2 quadruped** to autonomously search for, lock onto, and navigate to arbitrary natural-language targets in unstructured indoor environments. Combining **YOLO-World + ByteTrack**, **RGB-D 3D target projection**, a **hierarchical finite state machine (FSM)**, and **Nav2**.

---

## 🎥 Hardware Demonstrations

### Demo 1 - Mode A: Active Visual Servoing (Off-Axis Centering)
Demonstrates **sequence-gated step-and-settle yaw alignment** to resolve wide-angle bounding-box clipping. Centering an off-axis target into the image center (`±35 px` deadband) prior to 3D depth projection and Nav2 goal execution.

<!-- Drag and drop mode_a_demo.mp4 (27s, 5.1 MB) right below this line -->


https://github.com/user-attachments/assets/a08263a3-10b9-4a92-92bd-befc887d6bdf


### Demo 2 - Mode B: Active Viewpoint Exploration & Mid-Pulse Detection Interrupt
When the queried target (`"sneakers"`) starts outside the initial field of view, the FSM executes **oblique perspective arcs** followed by a **calibrated panoramic scan with mid-pulse detection interrupts**, locking onto the target in real time and performing closed-loop corrective alignment.

*Main view: Live ROS 2 action trigger, YOLO-World/ByteTrack detections, FSM state transitions, and Nav2 bridge logs. Bottom-left PiP: Physical Unitree Go2 execution.*

<!-- Drag and drop mode_b_telemetry.mp4 (46s, 2.3 MB) right below this line -->


https://github.com/user-attachments/assets/52bb896a-a8dc-42c3-959c-81ea5e1c84fe


<details>
<summary><b>📺 Expand Full-Screen Physical Robot View (Mode B)</b></summary>
<br>
<!-- Drag and drop mode_b_demo.mp4 (46s, 6.0 MB) right below this line -->


https://github.com/user-attachments/assets/73ec7b29-5749-4264-81b6-2a22ee68d90f


</details>

---

## 🏗️ System Architecture

The system bridges Python-based vision/language modules with low-latency C++ spatial projection and Nav2 goal execution via a custom ROS 2 action interface (`ExecuteCognitiveIntent.action`).

```text
+-----------------------+      /ExecuteCognitiveIntent (Action)

|  Voice / CLI Trigger  | ------------------------------------+
| voice_interface_node  |                                     v
+-----------------------+                         +-----------------------+

                                                  |  Cognitive FSM Node   |
+-----------------------+   2D Detections & IDs   | cognitive_fsm_node.py |

|  RealSense RGB-D Cam  | ----------------------> |  - Mode A: Servoing   |
+-----------------------+   (YOLO-World +         |  - Mode B: Exploration|

            |                ByteTrack)           |  - Mode C: Staging    |
            |                                     +-----------------------+

            | Depth + CameraInfo                            |
            v                                     Target ROI / 3D Query
+-----------------------+                                     |

| Target Projector (C++)| <-----------------------------------+
| target_projector_node |
+-----------------------+
            |  3D PoseStamped (map / odom)
            v
+-----------------------+      NavigateToPose     +-----------------------+

|   Nav2 Bridge (C++)   | ----------------------> |     Nav2 Stack &      |
|  nav2_bridge_node.cpp |                         |  Unitree Go2 Control  |
+-----------------------+                         +-----------------------+
```

---

## ⚙️ Key Technical Highlights

* **Three-Mode Active Perception FSM (`cognitive_fsm_node.py`):**
  * **Mode A - Active Visual Servoing:** Resolves wide-angle bounding-box clipping using sequence-gated step-and-settle yaw alignment, centering off-axis targets (e.g. u = 96.8px → 313.4px, within ±35px) prior to 3D projection.
  * **Mode B - Active Viewpoint Exploration:** Resolves viewpoint-dependent classification drops via oblique perspective arcs and a calibrated 360° panoramic scan with mid-pulse detection interrupts.
  * **Mode C - Long-Range Depth Staging:** Overrides the 5.8–6.0 m Intel RealSense stereo noise boundary with bearing-trimmed forward crawls until targets enter the high-fidelity depth envelope.
* **Open-Vocabulary Multi-Object Tracking (`yolo_bytetrack_node.py`):** Combines zero-shot text-prompted **YOLO-World** detection with **ByteTrack** temporal association to maintain persistent target IDs across camera motion and brief occlusions.
* **Hybrid C++ / Python ROS 2 Pipeline:** Offloads real-time 2D-to-3D depth deprojection (`target_projector_node.cpp`) and Nav2 action management (`nav2_bridge_node.cpp`) to C++ while keeping cognitive state orchestration (`cognitive_fsm_node.py`) and neural inference modular in Python.
* **Configurable Ablation & Modality Framework (`fsm_ablation.yaml`):** Provides isolated ON/OFF feature flags for Modes A, B, and C (`enable_mode_a/b/c`), geometric staging thresholds (`max_depth_range_m`, `center_tolerance_px`), and `voice` vs. `commandline` input switching for controlled single-variable hardware benchmarking.

---

## 🚀 Quick Start

### 1. Build the Workspace
```bash
cd ~/go2_nav2_ws
colcon build --packages-select go2_nav2_bridge --symlink-install
source install/setup.bash
```

### 2. Run the 5-Terminal Hardware Pipeline

**Terminal 1 - Configure CycloneDDS & Bring Up Go2 Hardware + Nav2:**
```bash
cd ~/go2_nav2_ws
export CYCLONEDDS_URI=/home/unitree/go2_nav2_ws/src/unitree_ros2/cyclonedds_ws/src/cyclonedds.xml
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source install/setup.bash
ros2 launch go2_nav2_bridge nav2_hardware_bringup.launch.py
```

**Terminal 2 - Start Intel RealSense RGB-D Camera (USB Reset, Aligned Depth & Low-Blur Exposure):**
```bash
ros2 launch realsense2_camera rs_launch.py initial_reset:=true depth_module.profile:=640x480x15 rgb_camera.profile:=640x480x30 align_depth.enable:=true rgb_camera.auto_exposure_priority:=false
```

**Terminal 3 - Launch Vision & Spatial Projection Pipeline (`yolo_bytetrack`, `target_projector`, `nav2_bridge`):**
```bash
cd ~/go2_nav2_ws && source install/setup.bash
ros2 launch go2_nav2_bridge tracking_pipeline.launch.py
```

**Terminal 4 - Start the Cognitive FSM Orchestrator:**
```bash
cd ~/go2_nav2_ws && source install/setup.bash
ros2 run go2_nav2_bridge cognitive_fsm_node.py
```

**Terminal 5 - Send a Natural-Language Navigation Goal via CLI Action:**
```bash
cd ~/go2_nav2_ws && source install/setup.bash
ros2 action send_goal /execute_cognitive_intent go2_nav2_bridge/action/ExecuteCognitiveIntent "{command: 'Go find the black sneakers'}" --feedback
```

---

## 🔬 Engineering Roadmap & Ongoing Improvements

Based on physical hardware profiling on the Unitree Go2, active next steps include:
1. **GPU / TensorRT FP16 Acceleration & Motion Coupling:** Migrating YOLO-World from CPU (~0.7 Hz) to TensorRT FP16 and coupling Mode B angular step velocity to detector frame rate to eliminate motion blur, inter-frame missed detections, and latency-induced scan overshoot.
2. **Anchor-Triggered Active Perception:** Querying `[target, anchor_1, anchor_2]` in a single pass so localized Mode B wiggling triggers selectively on spatial anchors or mid-confidence hypotheses.
3. **Foreground-Aware 3D Depth Filtering:** Upgrading `target_projector_node.cpp` from single-centroid depth lookup to eroded bounding-box percentile filtering to prevent background wall projection through hollow objects (e.g. chair legs).
4. **Full Nav2 Replacement with Deterministic Safe Control:** Replacing the Nav2 planner/behavior-tree stack with a custom deterministic Lyapunov/MPC velocity controller + Control Barrier Function (CBF-QP) safety filter to eliminate non-deterministic arrival yaw oscillations and unprompted recovery spins.
