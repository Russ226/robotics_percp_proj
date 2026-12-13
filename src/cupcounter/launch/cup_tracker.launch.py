"""Launch the dense cup tracker node.

Examples
--------
    ros2 launch cupcounter cup_tracker.launch.py tracker:=bytetrack
    ros2 launch cupcounter cup_tracker.launch.py tracker:=reid image_topic:=/image
    ros2 launch cupcounter cup_tracker.launch.py tracker:=sort publish_image:=false

The node needs ``ultralytics`` + ``torch``, which live in the workspace venv
(``~/mobile_ros2/venv``) rather than the system Python. The ``python`` argument
is used as a command prefix so the installed script runs under that interpreter;
set ``python:=''`` to fall back to the script's own shebang.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

DEFAULT_VENV_PYTHON = os.path.expanduser('~/mobile_ros2/venv/bin/python')


def generate_launch_description():
    args = [
        DeclareLaunchArgument(
            'tracker', default_value='bytetrack',
            description='Association backend: sort | bytetrack | reid'),
        DeclareLaunchArgument(
            'python', default_value=DEFAULT_VENV_PYTHON,
            description='Interpreter used to run the node (venv with ultralytics/torch)'),
        DeclareLaunchArgument(
            'image_topic', default_value='/image',
            description='Input sensor_msgs/Image topic'),
        DeclareLaunchArgument('model', default_value='yolov8n.pt'),
        DeclareLaunchArgument('class_name', default_value='cup'),
        DeclareLaunchArgument('conf', default_value='0.25'),
        DeclareLaunchArgument('iou', default_value='0.5'),
        DeclareLaunchArgument('imgsz', default_value='640'),
        DeclareLaunchArgument('device', default_value=''),
        DeclareLaunchArgument('min_hits', default_value='3'),
        DeclareLaunchArgument('publish_image', default_value='true'),
        DeclareLaunchArgument('annotated_topic', default_value='/cup_tracker/annotated'),
        DeclareLaunchArgument('count_topic', default_value='/cup_tracker/count'),
        DeclareLaunchArgument('detections_topic', default_value='/cup_tracker/detections'),
        DeclareLaunchArgument('tracker_config', default_value=''),
    ]

    node = Node(
        package='cupcounter',
        executable='cup_tracker_node.py',
        name='cup_tracker',
        output='screen',
        prefix=LaunchConfiguration('python'),
        parameters=[{
            'tracker': LaunchConfiguration('tracker'),
            'image_topic': LaunchConfiguration('image_topic'),
            'model': LaunchConfiguration('model'),
            'class_name': LaunchConfiguration('class_name'),
            'conf': LaunchConfiguration('conf'),
            'iou': LaunchConfiguration('iou'),
            'imgsz': LaunchConfiguration('imgsz'),
            'device': LaunchConfiguration('device'),
            'min_hits': LaunchConfiguration('min_hits'),
            'publish_image': LaunchConfiguration('publish_image'),
            'annotated_topic': LaunchConfiguration('annotated_topic'),
            'count_topic': LaunchConfiguration('count_topic'),
            'detections_topic': LaunchConfiguration('detections_topic'),
            'tracker_config': LaunchConfiguration('tracker_config'),
        }],
    )

    relay = Node(
            package='cupcounter',
            executable='compressed_to_raw_node.py',
            name='compressed_to_raw',
            output='screen',
            parameters=[{
                'in_topic': '/camera/image_raw/compressed',
                'out_topic': '/image',
            }],
        )
    

    return LaunchDescription(args + [node, relay])
