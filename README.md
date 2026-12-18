# monster_truck
monster truck codes. 

ssh to the jetson sdc5 ID 73

# steps to run again the experiments: 

1. run in terminator, inside the folder /monster_truck/ros/docker
    ```
    ./run_monster_truck_jetson.sh
    ```

2. ssh using the vs code and inside the folder `/ros_ws/src/rc_car/rc_car/real_car/esp32/pitch_control`
    ```
    python3 imu_esp32_node.py
    ```

3. In another terminal inside `/ros_ws/src/rc_car/rc_car/real_car/optitrack`
    ```
    python3 optitrack_ekf.py
    ```

4. In another terminal inside `/ros_ws/src/rc_car/rc_car/real_car/obstacles`
    ```
    python3 obstacles_mppi_node.py
    ```

**Note:** Remember in the terminal of step **1** press S to make the car run. 


# Training the GP and check the MPPI commands

```
python3 gp/train_gp.py gp/svgp_latest.pt logs/episode_*.csv
```

```
python3 mppi/check_mppi.py heldout logs/episode_*.csv
```

```
python3 mppi/check_mppi.py speed gp/svgp_latest.pt
```

### ESP low level control

The low level control located in the ESP32 is in 

```
/monster_truck/ros/src/rc_car/rc_car/real_car/esp32/pitch_control/car_pid_mppi
```