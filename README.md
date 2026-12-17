# noether_ros2
ROS2 integration for Noether tool path planning capabilities

## Running the GUI

The Noether GUI (`noether_gui_app` from the `noether_gui` package) automatically loads the GUI plugins provided by this
package via the `NOETHER_PLUGIN_LIBS` environment variable, which is set when the workspace is sourced.

### Option 1: Docker

1. Build the ROS 2 Jazzy image from the root of this repository:
   ```bash
   docker compose -f docker/docker-compose.yml build
   ```
   This produces `ghcr.io/ros-industrial/noether_ros:jazzy`.

2. Allow the container to access your X server:
   ```bash
   xhost +local:docker
   ```

3. Launch the GUI from the directory containing your meshes (e.g. the root of this repository, to use the files in `test/`):
   ```bash
   docker run --rm -it --network host --ipc host \
     -e DISPLAY=$DISPLAY -e QT_X11_NO_MITSHM=1 \
     -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
     -v "$PWD:$PWD" -w "$PWD" \
     --entrypoint bash ghcr.io/ros-industrial/noether_ros:jazzy \
     -c 'source /opt/noether_ros/install/setup.bash && ros2 run noether_gui noether_gui_app'
   ```
   - `-v "$PWD:$PWD" -w "$PWD"` mounts the current directory at the same path inside the container, so meshes and
     configuration files can be opened/saved from the GUI using the same paths as on the host.
   - `--entrypoint bash` overrides the image's default entrypoint, which launches the tool path planning server instead
     of the GUI.

4. When finished, revoke X server access:
   ```bash
   xhost -local:docker
   ```

#### Shortcut: `noether-gui` shell function

To avoid typing the full command each time, add this function to your `~/.bashrc`:
```bash
# Launch noether GUI (mounts current dir so meshes/configs are accessible)
noether-gui() {
  xhost +local:docker >/dev/null 2>&1
  docker run --rm -it --network host --ipc host \
    -e DISPLAY="$DISPLAY" -e QT_X11_NO_MITSHM=1 \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v "$PWD:$PWD" -w "$PWD" \
    --entrypoint bash ghcr.io/ros-industrial/noether_ros:jazzy \
    -c 'source /opt/noether_ros/install/setup.bash && ros2 run noether_gui noether_gui_app'
}
```
Then reload your shell (`source ~/.bashrc`) and launch the GUI from the directory containing your meshes:
```bash
cd path/to/meshes
noether-gui
```
A function (rather than an alias) is used so that `$PWD` is evaluated at launch time, not when the shell starts.

### Option 2: Native build (colcon)

Requires ROS 2 Jazzy.

```bash
source /opt/ros/jazzy/setup.bash
mkdir -p ~/noether_ws/src && cd ~/noether_ws
git clone https://github.com/ros-industrial/noether_ros2.git src/noether_ros2
vcs import src < src/noether_ros2/dependencies.repos
rosdep install --from-paths src -iry --skip-keys libvtk
colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
ros2 run noether_gui noether_gui_app
```

### Troubleshooting

- `could not connect to display` / `qt.qpa.xcb` errors: make sure `$DISPLAY` is set on the host and that you ran
  `xhost +local:docker` before starting the container.

## Running the tool path planning server

Using Docker (the image's default entrypoint starts the server):
```bash
docker compose -f docker/docker-compose.yml up
```

Or from a native build:
```bash
source install/setup.bash
ros2 run noether_ros noether_ros_tool_path_planning_server
```
