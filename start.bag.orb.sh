colcon build
source install/setup.sh 
ros2 launch cupcounter bag_slam.launch.py bag:=~/mobile_ros2/video_bags/run14 