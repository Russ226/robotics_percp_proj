colcon build
source install/setup.sh 
# run35
ros2 launch cupcounter bag_slam.launch.py bag:=/home/russ/mobile_ros2/video_bags/run38  rate:=0.50