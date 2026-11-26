# Repeat the ten-minute power comparison

Measure the ESP32-S3 using an INA219 in series with its 5 V supply. Read the INA219 from a separately powered ESP32-WROOM-32. Its default I²C wiring is GPIO21 for SDA and GPIO22 for SCL, with address 0x40 and a 0.1 Ω shunt. Use a common ground and a single power path through the shunt for the S3.

From the repository root, build the instrument with `system/sensor-node/scripts/pio-app.sh ina219-power-monitor run -e esp32-wroom-32`. Build `audio-ml-v3-live-trigger-wifi` for the always-on S3 and `audio-ml-v3-low-power-trigger-wifi` for the low-power S3. Install Python 3.10 or later and pyserial on a macOS playback host with `afplay`.

## Set local values

| Value | What to use |
| --- | --- |
| `WROOM_PORT` | The INA219 monitor board's USB serial port. Find it with `pio device list`, then set the variable, for example `WROOM_PORT=/dev/cu.usbserial-EXAMPLE`. |
| `/path/to/normalized` | Your normalized WAV dataset directory, with `cry/` and `non_cry/` subdirectories. |
| `scenario` | A new local directory outside the repository for the schedule and measurements. Use the same directory for both trials. |

The INA219 monitor reports over USB serial. The two ESP32-S3 variants use the [sensor setup portal](../../README.md#enroll-the-sensor). Enter the 2.4 GHz Wi-Fi name, password, and one-use receiver pairing code there when enrolling a fresh S3.

## Prepare and run the comparison

Prepare the schedule once. Supply 16 kHz mono PCM16 WAV files in a normalized dataset with at least six matching `cry/donateacry_*.wav` files and five eligible WAVs under `non_cry/`. Keep the generated schedule and measurements outside the repository.

```sh
runner=system/sensor-node/scripts/run_esp32_power_scenario.py
scenario=../esp32-power-repeat
python3 "$runner" --scenario-dir "$scenario" --dataset-root /path/to/normalized --seed 20260903 --volume 3.0 --prepare-only
python3 "$runner" --scenario-dir "$scenario" --dry-run
```

Keep the speaker position, volume, sensor placement, supply, and receiver configuration fixed. With the instrument running and the S3 running the corresponding firmware, execute one command per trial.

```sh
python3 "$runner" --scenario-dir "$scenario" --variant always-on --power-monitor-port "$WROOM_PORT"
python3 "$runner" --scenario-dir "$scenario" --variant low-power --power-monitor-port "$WROOM_PORT"
```

The variant argument labels the trial. Select the matching S3 firmware separately before each run. Check `test_valid` in the playback runner's final record, then compare the INA219 totals `charge_mc` and `energy_mj` across valid runs. Keep the original scenario directory for repeat trials.
