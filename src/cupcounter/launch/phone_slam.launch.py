import os
import shutil
from datetime import datetime

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    SetEnvironmentVariable,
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
    settings_default = os.path.join(this_pkg, 'config', 'Phone.yaml')

    vocab_arg = DeclareLaunchArgument('vocab', default_value=vocab_default)
    settings_arg = DeclareLaunchArgument('settings', default_value=settings_default)
    viewer_arg = DeclareLaunchArgument('viewer', default_value='true')
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    map_arg = DeclareLaunchArgument(
        'map', default_value='phone_map_' + timestamp, description='Map name; saved under ~/mobile_ros2/maps/<map>/')
    save_map_arg = DeclareLaunchArgument(
        'save_map', default_value='true', description='Persist the map at shutdown (Ctrl+C for a clean save)')
    load_map_arg = DeclareLaunchArgument(
        'load_map', default_value='', description='Name of a previously saved map to reuse instead of a new one')
    
    # fixed depdency issues
    orb_root = os.path.expanduser('~/ORB_SLAM3')
    lib_paths = ':'.join(filter(None, [
        os.path.join(orb_root, 'lib'),
        os.path.join(orb_root, 'Thirdparty', 'DBoW2', 'lib'),
        os.path.join(orb_root, 'Thirdparty', 'g2o', 'lib'),
        os.environ.get('LD_LIBRARY_PATH', ''),
    ]))
    set_ld_path = SetEnvironmentVariable('LD_LIBRARY_PATH', lib_paths)
    # only for live sessions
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

    def slam_setup(context):
        map_name = context.perform_substitution(LaunchConfiguration('map'))
        load_name = context.perform_substitution(LaunchConfiguration('load_map'))
        do_save = context.perform_substitution(
            LaunchConfiguration('save_map')).lower() == 'true'
        base_settings = context.perform_substitution(LaunchConfiguration('settings'))
        vocab = context.perform_substitution(LaunchConfiguration('vocab'))

        os.makedirs(MAPS_DIR, exist_ok=True)
        run_dir = os.path.join(MAPS_DIR, map_name)

        os.makedirs(run_dir, exist_ok=True)
        with open(base_settings) as f:
            lines = f.read().splitlines()
        lines = [ln for ln in lines if not ln.lstrip().startswith(
            ('System.LoadAtlasFromFile:', 'System.SaveAtlasToFile:'))]

        injected = []
        if load_name:
            # ORB-SLAM3 always reads "./<name>.osa" relative to the process
            # cwd, so copy the saved atlas into this run's directory.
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
                f.write('\n%s\n# Injected by phone_slam.launch.py\n%s\n'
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
        return [slam]

    return LaunchDescription([
        vocab_arg, settings_arg, viewer_arg,
        map_arg, save_map_arg, load_map_arg,
        set_ld_path,
        OpaqueFunction(function=slam_setup),
    ])
