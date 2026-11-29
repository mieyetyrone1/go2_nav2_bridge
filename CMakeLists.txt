cmake_minimum_required(VERSION 3.10)
if(POLICY CMP0148)
  cmake_policy(SET CMP0148 OLD)
endif()
project(go2_nav2_bridge)

if(NOT CMAKE_C_STANDARD)
  set(CMAKE_C_STANDARD 99)
endif()

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -std=c++17)
endif()

# Find all required packages
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(unitree_go REQUIRED)
find_package(unitree_api REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(action_msgs REQUIRED)

# Generate custom ExecuteCognitiveIntent action interface
rosidl_generate_interfaces(${PROJECT_NAME}
  "action/ExecuteCognitiveIntent.action"
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

# TARGET 1: Original Nav2 Hardware Bridge
add_executable(nav2_bridge_node
  src/nav2_bridge_node.cpp
  ${PROJECT_SOURCE_DIR}/../unitree_ros2/example/src/src/common/ros2_sport_client.cpp
)

target_include_directories(nav2_bridge_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/../unitree_ros2/example/src/include>
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/../unitree_ros2/example/src/include/common>
)

ament_target_dependencies(nav2_bridge_node 
  rclcpp 
  sensor_msgs
  geometry_msgs 
  unitree_go 
  unitree_api 
  nav_msgs 
  tf2_ros
  nav2_msgs
)

# TARGET 2: New Target Projection Node
add_executable(target_projector_node
  src/target_projector_node.cpp
)

ament_target_dependencies(target_projector_node 
  rclcpp 
  std_msgs
  sensor_msgs 
  geometry_msgs 
  message_filters 
  tf2_ros 
  tf2_geometry_msgs
)

# Installation Rules for C++ Executables
install(TARGETS
  nav2_bridge_node
  target_projector_node
  DESTINATION lib/${PROJECT_NAME}
)

# Install Python Cognitive FSM Node & Grammar helper for `ros2 run`
install(PROGRAMS
  scripts/cognitive_fsm_node.py
  scripts/fsm_grammar.py
  scripts/voice_interface_node.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

# Install Python scripts directory so ROS 2 can discover the executables
install(DIRECTORY
  scripts/
  DESTINATION share/${PROJECT_NAME}/scripts
  PATTERN "*" PERMISSIONS OWNER_EXECUTE OWNER_WRITE OWNER_READ GROUP_EXECUTE GROUP_READ WORLD_EXECUTE WORLD_READ
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()

