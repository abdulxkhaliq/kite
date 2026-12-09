"""Process checks shared by kite_sim.launch.py and kite_real.launch.py (not a launch file).

A sim and a real driver on the same ROS domain share /controller_manager, /joint_states and
/robot_description: commands meant for one reach the other. These helpers find such
processes on this machine so the launch files can refuse to start next to them.
"""
import os


def sim_channel(environ):
    """(ROS domain, gz partition): sims only interfere when both match."""
    return environ.get('ROS_DOMAIN_ID', '0') or '0', environ.get('GZ_PARTITION', '')


# Real-robot driver programs. The sim's controller manager lives inside `gz sim server`
# (gz_ros2_control), so a standalone ros2_control_node is always a real (or mock) driver.
DRIVER_PROGS = {'ros2_control_node', 'ur_ros2_control_node', 'dashboard_client'}


def running_conflicts(match_partition=True):
    """(sims, drivers): PIDs + command lines of processes that would clash with this launch.
    sims    - Gazebo servers/GUIs and move_group nodes on the same ROS domain + gz partition
              (match_partition=False: same ROS domain is enough - what matters to a real
              robot launch, which shares no gz-transport with a sim)
    drivers - real UR driver nodes on the same ROS domain (gz partition doesn't matter: they
              own /controller_manager, /joint_states and /robot_description)
    Looks at the actual program (argv), not the whole command line, so shells or editors
    that merely mention 'gz sim' don't count."""
    my_domain, my_partition = sim_channel(os.environ)
    sims, drivers = [], []
    for pid in filter(str.isdigit, os.listdir('/proc')):
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                argv = [a.decode(errors='replace') for a in f.read().split(b'\0') if a]
        except OSError:
            continue
        if not argv:
            continue
        prog = [os.path.basename(a) for a in argv[:3]]
        is_gz_sim = (('gz' in prog[:2] and 'sim' in argv[1:3])   # gz sim ... / ruby .../gz sim ...
                     or argv[0].startswith('gz sim'))           # server renames itself 'gz sim -s ...'
        is_move_group = prog[0] == 'move_group'
        is_driver = prog[0] in DRIVER_PROGS
        if not (is_gz_sim or is_move_group or is_driver):
            continue
        try:
            with open(f'/proc/{pid}/environ', 'rb') as f:
                env = dict(kv.decode(errors='replace').split('=', 1)
                           for kv in f.read().split(b'\0') if b'=' in kv)
        except OSError:
            env = {}                       # can't tell -> assume it collides
        domain, partition = sim_channel(env)
        line = f'{pid}  {" ".join(argv)[:120]}'
        if is_driver:
            if not env or domain == my_domain:
                drivers.append(line)
        elif not env or (domain == my_domain
                             and (partition == my_partition or not match_partition)):
            sims.append(line)
    return sims, drivers
