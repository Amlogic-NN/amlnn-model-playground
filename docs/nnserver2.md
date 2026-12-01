**English** | [中文](nnserver2.zh-CN.md)

# Install and verify nnserver2

This page follows the [nnserver2 package README](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/nnserver2/README.md). nnserver2 runs on the board; the PC connects through [amlnn-link](https://pypi.org/project/amlnn-link/) over a socket or USB. This is separate from the older Toolkit ADB + nnserver workflow.

The installer targets aarch64 Amlogic NPU boards with kernel 5.15 or newer. Linux needs /dev/adla0; Android also needs matching NPU libraries under /vendor/lib64. Installation requires root. Check the target OS and startup method first.

## Debian / Linux systemd board

Download the script on a PC, copy it to the board, inspect it, and run it as root:

~~~bash
curl -fL -o nnserver-install-linux-systemd.sh \
  https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/nnserver2/nnserver-install-linux-systemd.sh
scp nnserver-install-linux-systemd.sh root@BOARD_IP:/tmp/
ssh root@BOARD_IP 'sh /tmp/nnserver-install-linux-systemd.sh'
~~~

The script puts the binary in /usr/local/bin/nnserver2, startup files in /usr/local/share/nnserver2, and model data in /var/lib/nnserver by default. It registers and enables a systemd service but does **not** start it immediately. On the board, run:

~~~bash
systemctl start nnserver2
systemctl status nnserver2
/usr/local/share/nnserver2/nnserver_start.sh status
journalctl -u nnserver2 -n 50 --no-pager
~~~

The configuration file is /etc/nnserver.conf; run systemctl restart nnserver2 after editing it. To inspect the archive without installing, run sh nnserver-install-linux-systemd.sh extract DIR. Use install-only to copy files without registering the service. A full install changes the adbd USB configuration so nnserver2 can manage the composite USB gadget. If the board relies on USB ADB, check the access path and the [recovery steps in the package README](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/nnserver2/README.md) first.

## Android board

Download on a PC and transfer through ADB:

~~~bash
curl -fL -o nnserver-install-android.sh \
  https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/nnserver2/nnserver-install-android.sh
adb push nnserver-install-android.sh /data/local/tmp/
adb shell 'cd /data/local/tmp && sh nnserver-install-android.sh'
adb shell '/data/nn/nnserver/nnserver_start.sh start'
adb shell '/data/nn/nnserver/nnserver_start.sh status'
~~~

Android installs under /data/nn/nnserver and needs a root shell. The service does not automatically start after reboot; call start again or add it to the product startup flow. USB gadget mode may take over the ADB port. See the [package README](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/nnserver2/README.md) for recovery commands.

## Verify the PC connection

Install amlnn-link in a [separate PC virtual environment](get-started.md#5-pc-virtual-environment-and-board-classification). Socket transport uses port 8308 by default:

~~~bash
python tools/amlnn.py link list --transport socket --host BOARD_IP
~~~

For a command that prints the final image class, see the [MobileNetV2 classification demo](get-started.md#5-pc-virtual-environment-and-board-classification). link infer uploads and loads a local ADLA if needed; the model must be compatible with the board runtime.

Linux USB clients also need the libusb-1.0 runtime and device access permissions. Windows USB clients need a WinUSB binding. The USB gadget and nnserver2 must be running on the board. Use --transport usb to test USB, and optionally --dma for the DMA path. Check [amlnn-link](https://pypi.org/project/amlnn-link/) for client requirements.

The repository CLI does not automatically deploy or restart the board service when a link command runs. Check an already running board with link list before considering installation.