import os
import shutil
from datetime import datetime

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

MAPS_DIR = os.path.expanduser('~/mobile_ros2/maps')


def resolve_atlas(name):
    for candidate in (os.path.join(MAPS_DIR, name, name + '.osa'),
                      os.path.join(MAPS_DIR, name + '.osa')):
        if os.path.exists(candidate):
            return candidate
    return None


def generate_launch_description():
    this_pkg = get_package_share_directory('cupcounter')
    vocab_default = os.path.expanduser('~/ORB_SLAM3/Vocabulary/ORBvoc.txt')
    settings_default = os.path.join(this_pkg, 'config', 'Phone_tuned.yaml')

    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

    declared = [
        DeclareLaunchArgument('bag', default_value='', description='rosbag2 bag directory to play (empty = SLAM only)'),
        DeclareLaunchArgument('rate', default_value='1.0', description='Bag playback rate'),
        DeclareLaunchArgument('loop', default_value='false', description='Loop the bag'),
        DeclareLaunchArgument('bag_delay', default_value='15.0', description='Seconds to wait before playing the bag (lets mono load the ORB vocabulary first)'),
        DeclareLaunchArgument('vocab', default_value=vocab_default),
        DeclareLaunchArgument('settings', default_value=settings_default),
        DeclareLaunchArgument('viewer', default_value='true'),
        DeclareLaunchArgument('map', default_value='bag_map_' + timestamp, description='Map name; saved under ~/mobile_ros2/maps/<map>/'),
        DeclareLaunchArgument('save_map', default_value='true', description='Persist the map at shutdown (Ctrl+C for a clean save)'),
        DeclareLaunchArgument('load_map', default_value='', description='Name of a previously saved map to reuse'),
    ]

    # ORB_SLAM3 core + thirdparty shared libs live outside the install space
    orb_root = os.path.expanduser('~/ORB_SLAM3')
    lib_paths = ':'.join(filter(None, [
        os.path.join(orb_root, 'lib'),
        os.path.join(orb_root, 'Thirdparty', 'DBoW2', 'lib'),
        os.path.join(orb_root, 'Thirdparty', 'g2o', 'lib'),
        os.environ.get('LD_LIBRARY_PATH', ''),
    ]))
    set_ld_path = SetEnvironmentVariable('LD_LIBRARY_PATH', lib_paths)

    def setup(context):
        map_name = context.perform_substitution(LaunchConfiguration('map'))
        load_name = context.perform_substitution(LaunchConfiguration('load_map'))
        do_save = context.perform_substitution(
            LaunchConfiguration('save_map')).lower() == 'true'
        base_settings = context.perform_substitution(LaunchConfiguration('settings'))
        vocab = context.perform_substitution(LaunchConfiguration('vocab'))
        bag = os.path.expanduser(
            context.perform_substitution(LaunchConfiguration('bag')))
        rate = context.perform_substitution(LaunchConfiguration('rate'))
        loop = context.perform_substitution(
            LaunchConfiguration('loop')).lower() == 'true'
        delay = float(context.perform_substitution(LaunchConfiguration('bag_delay')))

        os.makedirs(MAPS_DIR, exist_ok=True)

        # One directory per run: holds the settings YAML, the .osa atlas and
        # the keyframe trajectory, so runs never overwrite each other.
        run_dir = os.path.join(MAPS_DIR, map_name)
        os.makedirs(run_dir, exist_ok=True)

        # Per-run settings copy with the dynamic map name injected
        # (System.SaveAtlasToFile is a static YAML key otherwise).
        with open(base_settings) as f:
            lines = f.read().splitlines()
        lines = [ln for ln in lines if not ln.lstrip().startswith(
            ('System.LoadAtlasFromFile:', 'System.SaveAtlasToFile:'))]

        injected = []
        if load_name:
            atlas = resolve_atlas(load_name)
            if atlas is None:
                raise RuntimeError(
                    'load_map:=%s - no atlas found at %s/%s.osa or %s/%s/%s.osa'
                    % (load_name, MAPS_DIR, load_name, MAPS_DIR, load_name, load_name))
            shutil.copyfile(atlas, os.path.join(run_dir, load_name + '.osa'))
            injected.append('System.LoadAtlasFromFile: "%s"' % load_name)
        elif do_save:
            injected.append('System.SaveAtlasToFile: "%s"' % map_name)

        run_settings = os.path.join(run_dir, map_name + '.yaml')
        with open(run_settings, 'w') as f:
            f.write('\n'.join(lines) + '\n')
            if injected:
                bar = '#' + '-' * 92
                f.write('\n%s\n# Injected by bag_slam.launch.py\n%s\n'
                        % (bar, bar))
                f.write('\n'.join(injected) + '\n')

        slam = Node(
            package='orbslam3',
            executable='mono',
            name='orb_slam3_mono',
            output='screen',
            cwd=run_dir,  
            parameters=[{
                'trajectory_file': os.path.join(
                    run_dir, map_name + '_KeyFrameTrajectory.txt'),
            }],
            arguments=[
                vocab,
                run_settings,
                PythonExpression([
                    "'--viewer' if '", LaunchConfiguration('viewer'),
                    "'.lower() == 'true' else '--no-viewer'",
                ]),
            ],
        )

        actions = [slam]
        if bag:
            cmd = ['ros2', 'bag', 'play', bag, '--rate', rate]
            if loop:
                cmd.append('--loop')
            actions.append(TimerAction(
                period=delay,
                actions=[ExecuteProcess(cmd=cmd, output='screen')],
            ))
        return actions

    return LaunchDescription(declared + [set_ld_path, OpaqueFunction(function=setup)])
