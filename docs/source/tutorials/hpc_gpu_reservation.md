# 通过 SSH 预约 HPC GPU 显存

准备要预约的 GPU 编号（如 `GPU1`）、显存额度（GB）、起止时间和用途。`hpc` 按服务器时间填写起止时间，精度为整点。若用户只指定了 1 小时且希望尽快开始，先查看服务器时间，再选择最近的可用完整小时。例如服务器时间为 20:14 时，先检查 21:00–22:00。

## 连接服务器

在交互式终端登录后查看服务器时间，再启动预约工具。

```bash
ssh -p 9980 yuguanchao@zz.irmv.top
```

```bash
date '+%F %T %Z'
hpc
```

Agent 可先用下面的命令检查 SSH 登录、`hpc` 路径和服务器时间。若受限环境报域名解析失败，按当前工具的权限流程使用允许联网的执行方式重试。

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes \
  -p 9980 yuguanchao@zz.irmv.top 'command -v hpc; date "+%F %T %Z"'
```

启动 `hpc` 时，为本地执行工具启用 PTY（例如 `tty: true`），保留会话 ID，并通过同一会话发送按键。`ssh -tt` 为远端分配 PTY。下面的命令可直接进入预约界面，固定的终端行列数方便查看表单。

```bash
TERM=xterm-256color ssh -tt -o BatchMode=yes -o ConnectTimeout=10 \
  -o StrictHostKeyChecking=yes -p 9980 yuguanchao@zz.irmv.top \
  'stty rows 42 cols 120; exec hpc'
```

## 填写并提交预约

1. `hpc` 打开后进入 `Overview`。这里显示当前显存用量，按 `2` 可查看 24 小时热图。按 `Tab` 进入 `My Reservations`，查看同一 GPU 上已有的预约和时段。
2. 再按 `Tab` 进入 `New Reservation`。用 `↑` 或 `↓` 移到目标 GPU，按空格选中。选中后才会出现对应的 `GPU<n> Memory (GB)` 字段。
3. 按 `Enter` 进入显存字段，输入所需的 GB 数。用 `↓` 或 `Enter` 切到 `Start` 和 `End`，按 `YYYY-MM-DD HH` 核对日期和小时。时间字段用 `←`、`→` 移动光标，用数字覆盖对应位。例如表单默认显示当天 `20` 到 `21` 时，在两个字段的小时个位分别输入 `1` 和 `2`，即可改为 `21` 到 `22`。
4. 在 `Reason` 写入实际用途，你需要在你写入的reason的末尾增加-codex，用于分辨codex的预约和我手动进行的预约。界面提示仅在同时持有超过两张 GPU 的预约时需要授权码，重叠预约也计入。用 `↓` 移到 `[ Submit ]`，确认 GPU、显存和起止时间后按 `Enter` 提交。
5. 看到 `Reserved 1 record(s)!` 后，按 `Shift+Tab` 返回 `My Reservations`，核对新记录的编号、GPU、显存和起止时间。必要时按 `r` 刷新。若提交后断线或结果不明确，重新登录查到预约列表后再决定是否补交。确认结果后按 `q` 退出 `hpc`。如果是先登录再手动运行 `hpc`，再输入 `exit` 退出 SSH。

通过会话工具发送按键时，可用 JavaScript 字符串 `"\t"` 表示 `Tab`、`"\x1b[Z"` 表示 `Shift+Tab`、`"\x1b[A"` 和 `"\x1b[B"` 表示 `↑` 和 `↓`、`"\r"` 表示 `Enter`、`" "` 表示空格。终端可能只返回变化的行。先根据当前焦点和返回结果确认操作，再发送下一步按键。

一次已验证的预约为 GPU1、1 GB、21:00–22:00，北京时间，编号 `#2120`。该时段与同账号的一笔 45 GB 预约重叠，系统接受了申请。后续预约以提交反馈和 `My Reservations` 中的记录为准。

## 服务器规则
1. 预约时长内，持续半个小时显存占用率不足50%会被回收
