[English](nnserver2.md) | **中文**

# 安装与验证 nnserver2

本页依据 [nnserver2 安装包 README](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/nnserver2/README.md) 编写。nnserver2 在板端运行；PC 通过 [amlnn-link](https://pypi.org/project/amlnn-link/) 使用 socket 或 USB 连接。与 Toolkit 旧版的 ADB + nnserver 流程分开使用。

安装包适用于 aarch64、内核 5.15 或更新的 Amlogic NPU 板卡。Linux 应有 /dev/adla0；Android 还需要匹配的 /vendor/lib64 NPU 库。安装命令需要 root。先确认所用的系统和启动方式。

## Debian / Linux systemd 板卡

在 PC 上下载脚本，再传到板卡；先阅读脚本内容，再以 root 执行：

~~~bash
curl -fL -o nnserver-install-linux-systemd.sh \
  https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/nnserver2/nnserver-install-linux-systemd.sh
scp nnserver-install-linux-systemd.sh root@BOARD_IP:/tmp/
ssh root@BOARD_IP 'sh /tmp/nnserver-install-linux-systemd.sh'
~~~

脚本把程序装入 /usr/local/bin/nnserver2，启动脚本装入 /usr/local/share/nnserver2，模型数据默认放在 /var/lib/nnserver；注册并启用 systemd 服务，但**不会立即启动**。在板卡上运行：

~~~bash
systemctl start nnserver2
systemctl status nnserver2
/usr/local/share/nnserver2/nnserver_start.sh status
journalctl -u nnserver2 -n 50 --no-pager
~~~

配置文件为 /etc/nnserver.conf；修改后运行 systemctl restart nnserver2。只需解包查看内容时，可运行 sh nnserver-install-linux-systemd.sh extract DIR；仅复制文件而不注册服务时用 install-only。完整安装会修改 adbd 的 USB 配置，由 nnserver2 管理复合 USB gadget；如果板卡当前依赖 USB ADB，请先确认访问方式和[原 README 的恢复步骤](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/nnserver2/README.md)。

## Android 板卡

在 PC 上下载并通过 ADB 传输：

~~~bash
curl -fL -o nnserver-install-android.sh \
  https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/nnserver2/nnserver-install-android.sh
adb push nnserver-install-android.sh /data/local/tmp/
adb shell 'cd /data/local/tmp && sh nnserver-install-android.sh'
adb shell '/data/nn/nnserver/nnserver_start.sh start'
adb shell '/data/nn/nnserver/nnserver_start.sh status'
~~~

Android 安装目录为 /data/nn/nnserver；安装需要 root shell。服务不会随系统启动，重启后需再次运行 start，或由产品的启动流程调用。USB gadget 模式可能接管 ADB 端口；具体恢复命令见[原 README](https://pub-8378326bd0fe4b1d9312a3847f6316a2.r2.dev/nnserver2/README.md)。

## PC 连接验证

先在[独立的 PC 虚拟环境](get-started.zh-CN.md#pc-侧虚拟环境与连板分类)安装 amlnn-link。socket 默认使用 8308 端口：

~~~bash
python tools/amlnn.py link list --transport socket --host BOARD_IP
~~~

直接显示最终类别的命令见[MobileNetV2 实测示例](get-started.zh-CN.md#pc-侧虚拟环境与连板分类)。`link infer` 会按需上传并加载本地 ADLA；模型须与当前板卡运行时兼容。

Linux USB 客户端还需要 libusb-1.0 运行库和设备访问权限；Windows USB 客户端需要 WinUSB 绑定。USB gadget 和 nnserver2 必须在板端正常运行。测试 USB 时用 --transport usb；DMA 路径可加 --dma。请按[amlnn-link 项目说明](https://pypi.org/project/amlnn-link/)核对具体客户端要求。

本仓库的统一 CLI 不会在执行 link 时自动部署或重启板端服务。已有运行中的板卡应先用 link list 验证，避免重复安装覆盖服务。
