# Teaching A Robot Object Permance

![](assets/image1.png) ![](assets/offline_pipeline.png)


# How To Run 
    - start.sh -> runs the mobile_sensor ros2 bridge
    - start.relay.sh -> starts the relay for the image node coming from the camera so that it can be viewable in rviz2
    - start.OrbSlam3.sh -> statrts orb slam3 live 
    - start.bag.orb.sg -> starts with orb slam with a prerecorded rosbag
            - bag:= bag location
            - rate := rosbag rate
            - loop := play in loop
            - bag_delay := delay before playing rosbag
            - viewer := orb slam3 viewer
            - map := orb slam3 map
            - save_map := save map
            - load_map := load map
    - start.cap_truck.sh -> 2d-2d live trackers
        - tracker := sort|bytetrack|reid
    
# Sample Collection
    - record_session.lvetrack.sh -> records live 2d-2d runs
    - record_session.sh -> records /image for later orb slam3 use


# Offline Processing
    - extractor/extract_keyframes.py -> creates frames from /image based on the timestamp of the keyframes
    - extractor/count_cups.py -> outputs results after processing keyframes 
    - dense_counter/extract_frames.py -> extracts also frames
    - track_cups.py -> 2d-2d correspondences tracker



