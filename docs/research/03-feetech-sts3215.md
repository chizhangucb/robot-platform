# Research 03: Feetech STS3215 bus protocol and Python library choice

Date: 2026-12-14. Sources are primary or vendor-distributor docs, fetched this session. Anything not fetched is listed under "Still unknown".

## Summary

- STS3215 speaks the Feetech SCS/SMS serial bus protocol: a Dynamixel protocol 1.0 style packet (0xFF 0xFF header, ID, length, instruction, params, inverted-sum checksum) with different instruction extras and little-endian words.
- Half-duplex TTL, 1 Mbps default, 10-bit frames.
- Torque Enable is address 40, one byte. Read it back after writing 0 to verify torque-off.
- Library landscape has shifted: LeRobot v0.4.0 depended on `feetech-servo-sdk` (a stale PyPI repack of the vendor SDK), but LeRobot main now uses `rustypot` instead.
- For rplat: write a thin in-house protocol layer behind `rplat.adapters` on `pyserial`, or wrap vendor `scservo_sdk` (MIT, pure Python). Do not wrap LeRobot's bus. See Recommendation.

## Findings

### Packet format and checksum
- Instruction packet: header `0xFF 0xFF`, ID, Length, Instruction, Parameters, Checksum. Status packet swaps Instruction for an ERROR byte. ID 0-253, 0xFE is broadcast. Length is N params + 2. Source: [Waveshare protocol page](https://docs.waveshare.com/Servo_Communication_Protocol).
- Checksum is `~(ID + Length + Instruction + params)`, lowest byte only. Source: same Waveshare page; vendor SDK does exactly this in `txPacket`: [protocol_packet_handler.py](https://github.com/ftservo/FTServo_Python/blob/main/scservo_sdk/protocol_packet_handler.py).
- Framing: 1 start, 8 data, 1 stop, no parity (10 bits). Question and answer style: controller sends, servo replies. Source: Waveshare page above.
- Example frames from Waveshare: ping ID 1 is `FF FF 01 02 01 FB`, reply `FF FF 01 02 00 FC`. Read 2 bytes at 0x38 from ID 1 is `FF FF 01 04 02 38 02 BE`.
- Byte order: ST series (magnetic encoder, so STS3215) is little-endian; SC series is big-endian. Source: Waveshare page. Vendor `sms_sts` sets the end flag to 0: [sms_sts.py](https://github.com/ftservo/FTServo_Python/blob/main/scservo_sdk/sms_sts.py).

### Instruction set
- PING 0x01, READ 0x02, WRITE 0x03, REG WRITE 0x04, ACTION 0x05, RESET 0x0A, SYNC READ 0x82, SYNC WRITE 0x83. Source: Waveshare page; vendor constants in [scservo_def.py](https://github.com/ftservo/FTServo_Python/blob/main/scservo_sdk/scservo_def.py) match (also lists 0x0B OFSCAL).
- Broadcast gets no reply except PING, and broadcast PING is unusable with several servos on the bus. SYNC READ replies come in listed ID order, with small time offsets between servos. Source: Waveshare page.
- SC series does not support SYNC READ (STS does). Source: Waveshare page.

### Relation to Dynamixel protocol 1.0
- Same shape: `0xFF 0xFF` header, ID, Length = params + 2, instruction codes 0x01-0x05, 0x83 sync write, broadcast 0xFE, checksum is NOT of the low byte of the sum. Source: [ROBOTIS Protocol 1.0](https://emanual.robotis.com/docs/en/dxl/protocol1/).
- Differences seen in the two sources: Feetech adds SYNC READ 0x82 (ROBOTIS 1.0 page lists Bulk Read 0x92 instead, no sync read) and RESET is 0x0A (ROBOTIS factory reset is 0x06). Error bit meanings differ: Feetech status register bits are voltage, encoder, temperature, current, load; Dynamixel 1.0 error bits are instruction, overload, checksum, range, overheat, angle limit, voltage. Sources: ROBOTIS page; [Waveshare memory table](https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation).
- The vendor SDK reports `getProtocolVersion()` as 1.0. Source: protocol_packet_handler.py link above. rustypot's README describes Feetech and Dynamixel v1 handled by one library with a shared bus: [rustypot README](https://github.com/pollen-robotics/rustypot).
- Inference (not stated by a source): mixing Feetech and Dynamixel on one bus is not advisable, since the control tables differ.

### Control table (STS3215)
From the vendor SDK constants ([sms_sts.py](https://github.com/ftservo/FTServo_Python/blob/main/scservo_sdk/sms_sts.py)) and the [Waveshare ST memory table](https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation):
- 3-4: model number (vendor ping example prints 1540, [README](https://github.com/Adam-Software/FEETECH-Servo-Python-SDK))
- 5: ID. 6: baud rate code. Codes 0-7 = 1000000, 500000, 250000, 128000, 115200, 76800, 57600, 38400; default 0.
- 33: mode (0 position, 1 constant speed, 2 PWM open loop, 3 stepper)
- 40: Torque Enable, 1 byte. 0 off, 1 on, 2 damping, 128 sets current position as 2048.
- 41: acceleration. 42-43: goal position. 44-45: goal time (vendor SDK `GOAL_TIME`; Waveshare calls it PWM open-loop speed, the sources disagree, check on hardware). 46-47: goal speed.
- 55: EPROM Lock (default 1; set 0 so EPROM writes persist across power-off)
- 56-57: present position (0.087 degree units, bit 15 direction). 58-59: present speed.
- 60-61: present load (duty cycle, 0.1% units, bit 10 direction)
- 62: voltage (0.1 V). 63: temperature (deg C). 65: status bits. 66: moving. 69-70: present current (vendor constants).
- Resolution 360/4096 per [Waveshare ST3215 wiki](https://www.waveshare.com/wiki/ST3215_Servo).

### Bus, baud, latency
- Half-duplex TTL bus, IDs 0-253, 1 Mbps in demo code, 6-12.6 V input. Source: [Waveshare ST3215 wiki](https://www.waveshare.com/wiki/ST3215_Servo).
- Baud options 38400 to 1 Mbps per the baud code table above.
- Vendor `port_handler.py` defaults to 1000000 baud and `LATENCY_TIMER = 50` (ms) added to each packet timeout: [port_handler.py](https://github.com/ftservo/FTServo_Python/blob/main/scservo_sdk/port_handler.py).
- LeRobot main uses a 50 ms default status-packet timeout, commented as longer than the 16 ms latency timer of a USB adapter: [motors_bus.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/motors/motors_bus.py).
- No documented per-transaction round-trip figure was found. Wire time at 1 Mbps and 10 bits per byte is 10 us per byte (arithmetic, estimate); a 2-byte read is 8 bytes out plus 8 back, so about 0.16 ms of wire time plus adapter latency (estimate). Measure on hardware.

### Library options
- Vendor `scservo_sdk` ([ftservo/FTServo_Python](https://github.com/ftservo/FTServo_Python)): MIT, not archived, last push 2026-10-26 per the GitHub API. Pure Python on pyserial. Not a clean PyPI package under Feetech's name; the repo has examples dirs plus the `scservo_sdk` package. Blocking API, returns `(value, comm_result, error)` tuples, has a shared `is_using` port flag, no thread safety stated.
- `feetech-servo-sdk` on PyPI: version 1.0.0 (2022-11-08), license Unlicense, summary "source code from official feetech repository", maintainer is a third party (vertigra), repo [Adam-Software/FEETECH-Servo-Python-SDK](https://github.com/Adam-Software/FEETECH-Servo-Python-SDK) last pushed 2022-11-08. It is a frozen repack, not the official upstream. Source: [PyPI JSON](https://pypi.org/pypi/feetech-servo-sdk/json).
- LeRobot `FeetechMotorsBus`: Apache-2.0, very active (v0.7.1 released 2026-12-10). In v0.4.0 the `feetech` extra was `feetech-servo-sdk>=1.0.0,<2.0.0` ([v0.4.0 pyproject](https://github.com/huggingface/lerobot/blob/v0.4.0/pyproject.toml)). On main, `FeetechMotorsBus` is a deprecated alias of `SerialMotorsBus`, built on `rustypot`, and the extra is `rustypot>=1.13.1,<2.0.0`: [pyproject](https://github.com/huggingface/lerobot/blob/main/pyproject.toml), [feetech.py](https://github.com/huggingface/lerobot/blob/main/src/lerobot/motors/feetech/feetech.py). Requires Python 3.12+ (pyproject), and drags the whole LeRobot package for a bus class. Its API churns across releases, so it is a poor stable dependency.
- `rustypot` (Pollen Robotics): Apache-2.0 in its Cargo.toml and GitHub, PyPI metadata shows no license field. Version 1.16.0, pushed 2026-12-10, Python 3.10+, macOS arm64 and x86_64 wheels for 1.16.0. Sources: [PyPI JSON](https://pypi.org/pypi/rustypot/json), [repo](https://github.com/pollen-robotics/rustypot). Compiled Rust extension with typed STS3215 controller, but the README example list of supported servos names Dynamixel models while the repo also has an STS3215 controller.
- Not evaluated: other third-party packages (Waveshare's `STServo_Python` zip, Rust `st3215` crate seen in search). Not fetched.

### macOS support
- `scservo_sdk` uses pyserial, so it should work on macOS with a USB-serial adapter (inference, not stated by Feetech). Its README says it was tested on Raspbian only: [README](https://github.com/Adam-Software/FEETECH-Servo-Python-SDK).
- LeRobot SO-101 guide has a Mac tab and shows ports like `/dev/tty.usbmodem...`: [so101.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/so101.mdx). So the SO-101 board enumerates on macOS.

### SO-101 context
- Follower arm uses 6 STS3215 with 1/345 gearing; the leader uses three differently geared motors. Source: [so101.mdx](https://github.com/huggingface/lerobot/blob/main/docs/source/so101.mdx).
- LeRobot `SerialMotorsBus` default baud is 1,000,000. Source: motors_bus.py link above.

### Torque-off verification
- Write 0 to address 40 (Torque Enable), then read address 40 back and require 0; also read status byte at 65 and the position to confirm nothing is fighting. Register meaning per Waveshare memory table above.
- LeRobot's `disable_torque` raises `ConnectionError` listing motors it could not reach, and its docstring warns that "unresponsive motors may remain torque-enabled". `set_torque` in rustypot writes `torque_enable` and tolerates retries; in the lines I read there is no read-back, only a write with status check. Sources: motors_bus.py; [rustypot bus.rs](https://github.com/pollen-robotics/rustypot/blob/master/src/bus.rs).
- So a read-back check is something rplat must add on top of any library, and a timeout on read-back must be treated as "torque state unknown", not "off".
- Torque value 2 (damping) is a distinct non-zero state: accept only 0 as verified-off.
- Lock register (55) matters for EEPROM writes, not for Torque Enable which is SRAM.

## Recommendation

- Keep all of it inside `rplat.adapters`. Do not take LeRobot as a dependency for the bus; it pulls a large stack and its bus class moved from `scservo_sdk` to `rustypot` between releases.
- Preferred: a small in-house STS3215 driver (about 150 lines (estimate): build packet, checksum, ping, read, write, sync read/write) on `pyserial`, using the vendor SDK as a reference implementation and the Waveshare memory table for addresses. Full control of timeouts, retries, and the torque-off read-back, which suits the safety layer.
- Fallback if speed matters: vendor `scservo_sdk` (MIT) vendored or pinned from git, wrapped behind an adapter interface. Avoid `feetech-servo-sdk` (frozen 2022 repack, third-party).
- Torque-off check: write 0 to 40, read 40 back, require exactly 0 within a deadline, else fail closed and flag unknown.

## Still unknown

- Official Feetech STS3215 datasheet and protocol PDF text: both PDFs fetched were image or compressed streams I could not read here, so the table above comes from vendor SDK source and Waveshare docs, not Feetech's own manual.
- Stall torque figure and exact operating temperature range (not found in text sources read).
- Measured round-trip latency and max sync read rate on a macOS USB adapter.
- Whether `rustypot`'s `set_torque` ever reads back (only grepped, not fully read).
- Whether scservo_sdk is thread safe, and exact behavior on macOS with non-standard baud (not tested; hardware not touched).
- Licensing of the PDF protocol docs (not relevant unless we copy tables into the repo).

## Links

- https://docs.waveshare.com/Servo_Communication_Protocol
- https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation
- https://www.waveshare.com/wiki/ST3215_Servo
- https://emanual.robotis.com/docs/en/dxl/protocol1/
- https://github.com/ftservo/FTServo_Python
- https://github.com/ftservo/FTServo_Python/blob/main/scservo_sdk/protocol_packet_handler.py
- https://github.com/ftservo/FTServo_Python/blob/main/scservo_sdk/sms_sts.py
- https://github.com/ftservo/FTServo_Python/blob/main/scservo_sdk/scservo_def.py
- https://github.com/ftservo/FTServo_Python/blob/main/scservo_sdk/port_handler.py
- https://github.com/Adam-Software/FEETECH-Servo-Python-SDK
- https://pypi.org/pypi/feetech-servo-sdk/json
- https://pypi.org/pypi/rustypot/json
- https://github.com/pollen-robotics/rustypot
- https://github.com/pollen-robotics/rustypot/blob/master/src/bus.rs
- https://github.com/huggingface/lerobot/blob/main/pyproject.toml
- https://github.com/huggingface/lerobot/blob/v0.4.0/pyproject.toml
- https://github.com/huggingface/lerobot/blob/main/src/lerobot/motors/feetech/feetech.py
- https://github.com/huggingface/lerobot/blob/main/src/lerobot/motors/motors_bus.py
- https://github.com/huggingface/lerobot/blob/main/docs/source/so101.mdx
